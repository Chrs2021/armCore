//! The instruction cache, virtually indexed like XScale's: 2048 sets of one 32-byte line. Code
//! that rewrites itself sees its old instructions until it invalidates, as on the real part.
//! Ported from uARM's icache.c.

use crate::mmu::Mmu;
use crate::Bus;

const LINE: u32 = 32;
const SETS: usize = 2048;
const USED: u32 = 1;
const PRIV: u32 = 2;

pub struct Icache {
    info: Vec<u32>,
    data: Vec<[u32; 8]>,
}

impl Icache {
    pub fn new() -> Icache {
        Icache { info: vec![0; SETS], data: vec![[0; 8]; SETS] }
    }

    pub fn inval(&mut self) {
        self.info.iter_mut().for_each(|i| *i = 0);
    }

    pub fn inval_addr(&mut self, va: u32) {
        let va = va & !(LINE - 1);
        let set = ((va >> 5) as usize) & (SETS - 1);
        if self.info[set] & (!(LINE - 1) | USED) == va | USED {
            self.info[set] = 0;
        }
    }

    /// Fetch `sz` (2 or 4) bytes of code at `va`; Err is the fault status.
    pub fn fetch<B: Bus>(&mut self, mmu: &mut Mmu, bus: &mut B, va: u32, sz: u32, privileged: bool) -> Result<u32, u8> {
        let off = va % LINE;
        let base = va - off;
        let set = ((base >> 5) as usize) & (SETS - 1);
        let info = self.info[set];
        let found = info & (!(LINE - 1) | USED) == base | USED;
        let need_read = !found || (!privileged && info & PRIV != 0);

        if need_read {
            let t = mmu.translate(bus, base, privileged, false)?;
            if !mmu.is_on() || !t.cacheable {
                // uncached: just the read asked for, nothing filled
                return bus.read(t.pa + off, sz).ok_or(0x0d);
            }
            let line = bus.read_line(t.pa).ok_or(0x0du8)?;
            self.data[set] = line;
            self.info[set] = base | if privileged { PRIV } else { 0 } | USED;
        }
        let w = self.data[set][(off >> 2) as usize];
        // an unprivileged fetch from a line privileged code filled was re-read above, so the
        // line's permission always matches here
        Ok(if sz == 4 { w } else { (w >> ((off & 2) * 8)) & 0xffff })
    }
}

impl Default for Icache {
    fn default() -> Self {
        Self::new()
    }
}
