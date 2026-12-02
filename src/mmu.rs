//! ARMv5 / XScale MMU: section, coarse and fine page tables, the four-way AP subpages, domains,
//! and XScale's extended small pages. Ported from uARM's MMU.c, including its TLB shape (128
//! hashed buckets of two), which only caches what a table walk would find again.

use crate::Bus;

pub const MAP_CACHEABLE: u8 = 0x01;

const TLB_BUCKETS: usize = 128;
const TLB_WAYS: usize = 2;

#[derive(Clone, Copy, Default)]
struct TlbEntry {
    pa: u32,
    va: u32,
    sz: u32,
    ap: u8,
    domain: u8,
    c: bool,
}

pub struct Mmu {
    /// translation table base, or None while the MMU is off
    pub ttb: Option<u32>,
    pub s: bool,
    pub r: bool,
    pub domains: u32,
    read_pos: [u8; TLB_BUCKETS],
    repl_pos: [u8; TLB_BUCKETS],
    tlb: [[TlbEntry; TLB_WAYS]; TLB_BUCKETS],
    /// a micro-TLB in front of the TLB: the last successful translations of 1 KB pages, by
    /// privilege and access (tag: the page | write << 1 | privileged), each with what to add
    /// to the address, whether it's cacheable, its domain and that domain's access then (a hit
    /// needs the same access now: Palm OS writes the domains thousands of times a second);
    /// emptied with the TLB, and when the S and R bits change (cfg). Not in uARM compat mode,
    /// whose TLB it would bypass.
    micro: [(u32, u32, bool, u8, u8); MICRO],
    micro_cfg: u64,
    /// the domain of the last translation checked
    last_dom: u8,
}

const MICRO: usize = 256;
/// an empty slot's tag: the privileged read of page 0, which is then never kept
const MICRO_EMPTY: u32 = 1;

/// A translation: the physical address and whether the mapping is cacheable.
pub struct Translation {
    pub pa: u32,
    pub cacheable: bool,
}

impl Mmu {
    pub fn new() -> Mmu {
        Mmu {
            ttb: None,
            s: false,
            r: false,
            domains: 0,
            read_pos: [0; TLB_BUCKETS],
            repl_pos: [0; TLB_BUCKETS],
            tlb: [[TlbEntry::default(); TLB_WAYS]; TLB_BUCKETS],
            micro: [(MICRO_EMPTY, 0, false, 0, 0); MICRO],
            micro_cfg: 0,
            last_dom: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ttb = None;
        self.flush();
    }

    pub fn flush(&mut self) {
        self.repl_pos = [0; TLB_BUCKETS];
        self.tlb = [[TlbEntry::default(); TLB_WAYS]; TLB_BUCKETS];
        self.micro = [(MICRO_EMPTY, 0, false, 0, 0); MICRO];
    }

    pub fn set_ttb(&mut self, ttb: Option<u32>) {
        self.flush();
        self.ttb = ttb;
    }

    pub fn is_on(&self) -> bool {
        self.ttb.is_some()
    }

    fn hash(addr: u32) -> usize {
        let a = addr >> 10;
        ((a ^ (a >> 5) ^ (a >> 10)) as usize) % TLB_BUCKETS
    }

    /// Translate `va`; Err is the fault status (FSR) to report.
    pub fn translate<B: Bus>(&mut self, bus: &mut B, adr: u32, privileged: bool, write: bool) -> Result<Translation, u8> {
        if self.ttb.is_none() {
            return Ok(Translation { pa: adr, cacheable: false });
        }
        if crate::compat() {
            return self.translate_tlb(bus, adr, privileged, write);
        }
        let cfg = (self.s as u64) << 32 | (self.r as u64) << 33;
        if cfg != self.micro_cfg {
            self.micro = [(MICRO_EMPTY, 0, false, 0, 0); MICRO];
            self.micro_cfg = cfg;
        }
        let tag = (adr & !0x3ff) | (write as u32) << 1 | privileged as u32;
        let slot = ((adr >> 10) as usize) & (MICRO - 1);
        let (t, add, c, dom, acc) = self.micro[slot];
        if t == tag && tag != MICRO_EMPTY && (self.domains >> (dom * 2)) & 3 == acc as u32 {
            return Ok(Translation { pa: adr.wrapping_add(add), cacheable: c });
        }
        let r = self.translate_tlb(bus, adr, privileged, write);
        if let Ok(tr) = &r {
            let dom = self.last_dom;
            self.micro[slot] = (tag, tr.pa.wrapping_sub(adr), tr.cacheable, dom, ((self.domains >> (dom * 2)) & 3) as u8);
        }
        r
    }

    fn translate_tlb<B: Bus>(&mut self, bus: &mut B, adr: u32, privileged: bool, write: bool) -> Result<Translation, u8> {
        let ttb = match self.ttb {
            None => return Ok(Translation { pa: adr, cacheable: false }),
            Some(t) => t,
        };
        let bucket = Self::hash(adr);
        let (mut pa, mut va, mut sz, mut ap, dom, c);
        let mut section = false;

        // the TLB
        let mut i = self.read_pos[bucket] as usize;
        let mut hit = None;
        for _ in 0..TLB_WAYS {
            let e = self.tlb[bucket][i];
            if adr >= e.va && adr.wrapping_sub(e.va) < e.sz {
                hit = Some(e);
                self.read_pos[bucket] = i as u8;
                break;
            }
            i = (i + TLB_WAYS - 1) % TLB_WAYS;
        }
        if let Some(e) = hit {
            pa = e.pa;
            va = e.va;
            ap = e.ap;
            dom = e.domain;
            c = e.c;
        } else {
            if ttb & 3 != 0 {
                return Err(0x01);
            }
            let mut t = bus.read(ttb.wrapping_add((adr & 0xFFF0_0000) >> 18), 4).ok_or(0x0Cu8)?;
            dom = ((t >> 5) & 0x0F) as u8;
            let mut coarse = true;
            let mut pxa_tex_page = false;
            match t & 3 {
                0 => return Err(0x5),
                1 => {
                    t &= 0xFFFF_FC00;
                    t = t.wrapping_add((adr & 0x000F_F000) >> 10);
                }
                2 => {
                    pa = t & 0xFFF0_0000;
                    va = adr & 0xFFF0_0000;
                    sz = 1 << 20;
                    ap = ((t >> 10) & 3) as u8;
                    c = t & 0x08 != 0;
                    section = true;
                    self.insert(bucket, pa, va, sz, ap, dom, c);
                    return self.check(adr, pa, va, ap, dom, c, section, privileged, write);
                }
                _ => {
                    coarse = false;
                    t &= 0xFFFF_F000;
                    t = t.wrapping_add((adr & 0x000F_FC00) >> 8);
                }
            }
            let t2 = bus.read(t, 4).ok_or(0x0E | (dom << 4))?;
            c = t2 & 0x08 != 0;
            match t2 & 3 {
                0 => return Err(0x07 | (dom << 4)),
                1 => {
                    pa = t2 & 0xFFFF_0000;
                    va = adr & 0xFFFF_0000;
                    sz = 65536;
                    ap = ((adr >> 14) & 3) as u8;
                }
                2 => {
                    ap = ((adr >> 10) & 3) as u8;
                    pa = t2 & 0xFFFF_F000;
                    va = adr & 0xFFFF_F000;
                    sz = 4096;
                }
                _ => {
                    if coarse {
                        // XScale's extended small page (TEX) in a coarse table
                        pxa_tex_page = true;
                        ap = 0;
                        pa = t2 & 0xFFFF_F000;
                        va = adr & 0xFFFF_F000;
                        sz = 4096;
                    } else {
                        pa = t2 & 0xFFFF_FC00;
                        va = adr & 0xFFFF_FC00;
                        ap = ((t2 >> 4) & 3) as u8;
                        sz = 1024;
                        self.insert(bucket, pa, va, sz, ap, dom, c);
                        return self.check(adr, pa, va, ap, dom, c, section, privileged, write);
                    }
                }
            }
            // four AP subpages
            let aps = (t2 >> 4) & 0xFF;
            if pxa_tex_page || ((aps & 0x0F) == (aps >> 4) && (aps & 0x03) == ((aps >> 2) & 0x03)) {
                ap = ((t2 >> 4) & 3) as u8;
            } else {
                sz /= 4;
                pa = pa.wrapping_add(ap as u32 * sz);
                va = va.wrapping_add(ap as u32 * sz);
                ap = ((t2 >> (4 + 2 * ap as u32)) & 3) as u8;
            }
            self.insert(bucket, pa, va, sz, ap, dom, c);
        }
        self.check(adr, pa, va, ap, dom, c, section, privileged, write)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(&mut self, bucket: usize, pa: u32, va: u32, sz: u32, ap: u8, domain: u8, c: bool) {
        let r = self.repl_pos[bucket] as usize;
        self.tlb[bucket][r] = TlbEntry { pa, va, sz, ap, domain, c };
        self.read_pos[bucket] = r as u8;
        self.repl_pos[bucket] = ((r + 1) % TLB_WAYS) as u8;
    }

    #[allow(clippy::too_many_arguments)]
    fn check(&mut self, adr: u32, pa: u32, va: u32, ap: u8, dom: u8, c: bool, section: bool, privileged: bool, write: bool) -> Result<Translation, u8> {
        self.last_dom = dom;
        let ok = Ok(Translation { pa: adr.wrapping_sub(va).wrapping_add(pa), cacheable: c });
        match (self.domains >> (dom * 2)) & 3 {
            0 | 2 => return Err((if section { 0x08 } else { 0x0B }) | (dom << 4)),
            3 => return ok,
            _ => {}
        }
        let allowed = match ap {
            0 => !(write || (!self.r && (!privileged || !self.s))),
            1 => privileged,
            2 => !(!privileged && write),
            _ => true,
        };
        if allowed {
            ok
        } else {
            Err((if section { 0x0D } else { 0x0F }) | (dom << 4))
        }
    }
}

impl Default for Mmu {
    fn default() -> Self {
        Self::new()
    }
}
