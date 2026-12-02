//! Intel Wireless MMX (iWMMXt), the PXA27x's SIMD unit on coprocessors 0 and 1, for the XScale
//! (`Arch::V5`) when `Cpu::wmmx` is set. The arithmetic follows uARM's pxa270_WMMX.c; the
//! instruction decode follows the architecture's encodings (as binutils and QEMU have them),
//! as uARM's register-transfer dispatch never reaches TBCST/TINSR/TEXTRM/TMOVMSK/TORC/TANDC/
//! TEXTRC, swaps WUNPCKEH/EL, and rejects the wCGR forms of the shifts.
//!
//! wCASF keeps per-lane N/Z/C/V in fields of 32/lanes bits (N the top bit of each field);
//! wCSSF is sticky saturation, one bit per byte position of the lane.

use super::*;

#[derive(Clone, Debug, Default)]
pub struct Wmmx {
    pub r: [u64; 16],
    pub cgr: [u32; 4],
    pub casf: u32,
    pub cssf: u32,
    pub con: u32,
}

const WCID: u32 = 0x6905_1000;

#[inline]
fn mask(sz: u32) -> u64 {
    if sz == 64 {
        u64::MAX
    } else {
        (1u64 << sz) - 1
    }
}
#[inline]
fn get(v: u64, sz: u32, i: usize) -> u64 {
    (v >> (i as u32 * sz)) & mask(sz)
}
#[inline]
fn sget(v: u64, sz: u32, i: usize) -> i64 {
    sext(get(v, sz, i), sz)
}
#[inline]
fn sext(x: u64, sz: u32) -> i64 {
    if sz == 64 {
        x as i64
    } else {
        ((x << (64 - sz)) as i64) >> (64 - sz)
    }
}
#[inline]
fn put(v: &mut u64, sz: u32, i: usize, x: u64) {
    let m = mask(sz) << (i as u32 * sz);
    *v = (*v & !m) | ((x << (i as u32 * sz)) & m);
}
/// The lane size a two-bit "ww" field names (0 = byte .. 3 = double word).
#[inline]
fn size_of(ww: u32) -> u32 {
    8 << ww
}

impl Wmmx {
    /// wCASF for a result: N and Z of each lane (C and V clear).
    fn nz(&mut self, v: u64, sz: u32) {
        let lanes = (64 / sz) as usize;
        let fw = 32 / lanes as u32;
        let mut f = 0u32;
        for i in 0..lanes {
            let x = get(v, sz, i);
            if x >> (sz - 1) & 1 != 0 {
                f |= 1 << (i as u32 * fw + fw - 1);
            }
            if x == 0 {
                f |= 1 << (i as u32 * fw + fw - 2);
            }
        }
        self.casf = f;
        self.con |= 1;
    }

    fn lane_flags(&mut self, sz: u32, i: usize, n: bool, z: bool, c: bool, v: bool) {
        let fw = 32 / (64 / sz);
        let b = i as u32 * fw + fw - 4;
        self.casf |= (v as u32) << b | (c as u32) << (b + 1) | (z as u32) << (b + 2) | (n as u32) << (b + 3);
    }

    fn sat(&mut self, sz: u32, i: usize) {
        self.cssf |= 1 << (i as u32 * (sz / 8));
        self.con |= 1;
    }

    fn set(&mut self, d: usize, v: u64) {
        self.r[d] = v;
        self.con |= 2;
    }

    /// CDP on coprocessor 0 or 1: None when the encoding is not an iWMMXt operation.
    fn cdp(&mut self, cp1: bool, op1: u32, d: usize, n: usize, m: usize, op2: u32) -> Option<()> {
        let (a, b) = (self.r[n], self.r[m]);
        match (cp1, op2) {
            (false, 0) => match op1 {
                0..=3 => {
                    let v = match op1 {
                        0 => a | b,
                        1 => a ^ b,
                        2 => a & b,
                        _ => a & !b,
                    };
                    self.set(d, v);
                    self.nz(v, 64);
                }
                8 | 9 | 12 | 13 => {
                    // WAVG2: unsigned average, rounding with bit 0
                    let sz = if op1 & 4 != 0 { 16 } else { 8 };
                    let mut v = 0;
                    for i in 0..(64 / sz) as usize {
                        put(&mut v, sz, i, (get(a, sz, i) + get(b, sz, i) + (op1 & 1) as u64) / 2);
                    }
                    self.set(d, v);
                    self.nz(v, sz);
                }
                _ => return None,
            },
            (false, 1) => {
                // WALIGNI #imm / WALIGNR wCGRn: bytes of wRm:wRn from byte `by`
                let by = match op1 {
                    0..=7 => op1,
                    8..=11 => self.cgr[(op1 & 3) as usize] & 7,
                    _ => return None,
                };
                let v = if by == 0 { a } else { a >> (8 * by) | b << (64 - 8 * by) };
                self.set(d, v);
            }
            (_, 2) => {
                let by = if cp1 { self.cgr[m & 3] as u64 } else { b };
                self.shift(op1, d, a, by)?;
            }
            (false, 3) => {
                // WCMPEQ (op1 bit 0 clear), WCMPGTU/S (bit 1 = signed)
                let sz = size_of(op1 >> 2);
                if sz == 64 || (op1 & 1 == 0 && op1 & 2 != 0) {
                    return None;
                }
                let mut v = 0;
                for i in 0..(64 / sz) as usize {
                    let t = match op1 & 3 {
                        0 => get(a, sz, i) == get(b, sz, i),
                        1 => get(a, sz, i) > get(b, sz, i),
                        _ => sget(a, sz, i) > sget(b, sz, i),
                    };
                    put(&mut v, sz, i, if t { u64::MAX } else { 0 });
                }
                self.set(d, v);
                self.nz(v, sz);
            }
            (false, 4) => self.pack(op1, d, a, b)?,
            (false, 6) | (false, 7) => self.unpack(op1, op2 == 6, d, a, b)?,
            (true, 0) => {
                let mut v = self.r[d];
                match op1 {
                    0 | 2 => {
                        v = 0;
                        for i in 0..4 {
                            put(&mut v, 16, i, get(a, 16, i).wrapping_mul(get(b, 16, i)));
                        }
                    }
                    1 => {
                        v = 0;
                        for i in 0..4 {
                            put(&mut v, 16, i, (get(a, 16, i) * get(b, 16, i)) >> 16);
                        }
                    }
                    3 => {
                        v = 0;
                        for i in 0..4 {
                            put(&mut v, 16, i, ((sget(a, 16, i) * sget(b, 16, i)) >> 16) as u64);
                        }
                    }
                    4..=7 => {
                        // WMAC{U,S}{,Z}: the four products summed into the 64-bit wRd
                        if op1 & 1 != 0 {
                            v = 0;
                        }
                        for i in 0..4 {
                            let p = if op1 & 2 != 0 { (sget(a, 16, i) * sget(b, 16, i)) as u64 } else { get(a, 16, i) * get(b, 16, i) };
                            v = v.wrapping_add(p);
                        }
                    }
                    8 | 10 => {
                        // WMADD{U,S}: pairs of products into two words
                        v = 0;
                        for i in 0..2 {
                            let s = if op1 == 10 {
                                (sget(a, 16, 2 * i) * sget(b, 16, 2 * i) + sget(a, 16, 2 * i + 1) * sget(b, 16, 2 * i + 1)) as u64
                            } else {
                                get(a, 16, 2 * i) * get(b, 16, 2 * i) + get(a, 16, 2 * i + 1) * get(b, 16, 2 * i + 1)
                            };
                            put(&mut v, 32, i, s);
                        }
                    }
                    _ => return None,
                }
                self.set(d, v);
            }
            (true, 1) => {
                // WSAD{B,H}{,Z}: sum of absolute differences into the low word
                if op1 & !5 != 0 {
                    return None;
                }
                let sz = if op1 & 4 != 0 { 16 } else { 8 };
                let mut sum = if op1 & 1 != 0 { 0 } else { self.r[d] as u32 };
                for i in 0..(64 / sz) as usize {
                    sum = sum.wrapping_add(get(a, sz, i).abs_diff(get(b, sz, i)) as u32);
                }
                self.set(d, sum as u64);
            }
            (true, 3) => {
                // WMAX/WMIN: bit 0 = min, bit 1 = signed
                let sz = size_of(op1 >> 2);
                if sz == 64 {
                    return None;
                }
                let mut v = 0;
                for i in 0..(64 / sz) as usize {
                    let take_a = match op1 & 3 {
                        0 => get(a, sz, i) > get(b, sz, i),
                        1 => get(a, sz, i) < get(b, sz, i),
                        2 => sget(a, sz, i) > sget(b, sz, i),
                        _ => sget(a, sz, i) < sget(b, sz, i),
                    };
                    put(&mut v, sz, i, if take_a { get(a, sz, i) } else { get(b, sz, i) });
                }
                self.set(d, v);
            }
            (true, 4) | (true, 5) => self.addsub(op1, op2 == 5, d, a, b)?,
            (true, 6) => {
                // WACC: the unsigned lanes of wRn summed
                if op1 & 3 != 0 || op1 >> 2 == 3 {
                    return None;
                }
                let sz = size_of(op1 >> 2);
                let mut s = 0u64;
                for i in 0..(64 / sz) as usize {
                    s = s.wrapping_add(get(a, sz, i));
                }
                self.set(d, s);
            }
            (true, 7) => {
                // WSHUFH #imm8 (op1:CRm)
                let mut which = op1 << 4 | m as u32;
                let mut v = 0;
                for i in 0..4 {
                    put(&mut v, 16, i, get(a, 16, (which & 3) as usize));
                    which >>= 2;
                }
                self.set(d, v);
                self.nz(v, 16);
            }
            _ => return None,
        }
        Some(())
    }

    fn shift(&mut self, op1: u32, d: usize, a: u64, by: u64) -> Option<()> {
        let sz = size_of(op1 >> 2);
        if op1 >> 2 == 0 {
            return None;
        }
        let mut v = 0;
        for i in 0..(64 / sz) as usize {
            let x = get(a, sz, i);
            let r = match op1 & 3 {
                0 => (sext(x, sz) >> by.min(sz as u64 - 1)) as u64,
                1 => {
                    if by >= sz as u64 {
                        0
                    } else {
                        x << by
                    }
                }
                2 => {
                    if by >= sz as u64 {
                        0
                    } else {
                        x >> by
                    }
                }
                _ => {
                    let k = (by % sz as u64) as u32;
                    if k == 0 {
                        x
                    } else {
                        (x >> k | x << (sz - k)) & mask(sz)
                    }
                }
            };
            put(&mut v, sz, i, r);
        }
        self.set(d, v);
        self.nz(v, sz);
        Some(())
    }

    /// WPACK{H,W,D}{US,SS}: the lanes of wRn then wRm, halved in width with saturation.
    fn pack(&mut self, op1: u32, d: usize, a: u64, b: u64) -> Option<()> {
        let src = size_of(op1 >> 2);
        if op1 >> 2 == 0 || op1 & 3 == 0 || op1 & 3 == 2 {
            return None;
        }
        let signed = op1 & 2 != 0;
        let dst = src / 2;
        let half = (64 / src) as usize;
        let (lo, hi) = if signed { (-(1i64 << (dst - 1)), (1i64 << (dst - 1)) - 1) } else { (0, ((1u64 << dst) - 1) as i64) };
        let mut v = 0;
        self.casf = 0;
        for i in 0..2 * half {
            let x = sget(if i < half { a } else { b }, src, i % half);
            let y = if x < lo {
                self.sat(dst, i);
                lo
            } else if x > hi {
                self.sat(dst, i);
                hi
            } else {
                x
            };
            put(&mut v, dst, i, y as u64);
        }
        self.set(d, v);
        self.nz(v, dst);
        Some(())
    }

    /// WUNPCKE{U,S}{H,L} (op1 bit 0 clear): half the lanes of wRn widened; WUNPCKI{H,L}: the
    /// high or low lanes of wRn and wRm interleaved.
    fn unpack(&mut self, op1: u32, high: bool, d: usize, a: u64, b: u64) -> Option<()> {
        let sz = size_of(op1 >> 2);
        if sz == 64 {
            return None;
        }
        let lanes = (64 / sz) as usize;
        let base = if high { lanes / 2 } else { 0 };
        let mut v = 0;
        if op1 & 1 == 0 {
            let signed = op1 & 2 != 0;
            for i in 0..lanes / 2 {
                let x = if signed { sget(a, sz, base + i) as u64 } else { get(a, sz, base + i) };
                put(&mut v, sz * 2, i, x);
            }
            self.set(d, v);
            self.nz(v, sz * 2);
        } else {
            if op1 & 2 != 0 {
                return None;
            }
            for i in 0..lanes {
                put(&mut v, sz, i, get(if i & 1 != 0 { b } else { a }, sz, base + i / 2));
            }
            self.set(d, v);
            self.nz(v, sz);
        }
        Some(())
    }

    /// WADD/WSUB, modular (ss 00), unsigned saturating (01) or signed saturating (11).
    fn addsub(&mut self, op1: u32, sub: bool, d: usize, a: u64, b: u64) -> Option<()> {
        let sz = size_of(op1 >> 2);
        let mode = op1 & 3;
        if sz == 64 || mode == 2 {
            return None;
        }
        let mut v = 0;
        self.casf = 0;
        for i in 0..(64 / sz) as usize {
            let (x, y) = (get(a, sz, i), get(b, sz, i));
            let (sx, sy) = (sext(x, sz), sext(y, sz));
            let raw = if sub { x.wrapping_sub(y) } else { x.wrapping_add(y) } & mask(sz);
            let carry = if sub { x >= y } else { x + y > mask(sz) };
            let sres = if sub { sx - sy } else { sx + sy };
            let ovf = sres != sext(raw, sz);
            let r = match mode {
                0 => raw,
                1 => {
                    let u = if sub { x as i128 - y as i128 } else { x as i128 + y as i128 };
                    if u < 0 {
                        self.sat(sz, i);
                        0
                    } else if u > mask(sz) as i128 {
                        self.sat(sz, i);
                        mask(sz)
                    } else {
                        u as u64
                    }
                }
                _ => {
                    let (lo, hi) = (-(1i64 << (sz - 1)), (1i64 << (sz - 1)) - 1);
                    if sres < lo {
                        self.sat(sz, i);
                        lo as u64 & mask(sz)
                    } else if sres > hi {
                        self.sat(sz, i);
                        hi as u64
                    } else {
                        raw
                    }
                }
            };
            put(&mut v, sz, i, r);
            self.lane_flags(sz, i, r >> (sz - 1) & 1 != 0, r == 0, carry, ovf && mode == 0);
        }
        self.set(d, v);
        self.con |= 1;
        Some(())
    }

    fn control(&self, n: usize) -> Option<u32> {
        Some(match n {
            0 => WCID,
            1 => self.con,
            2 => self.cssf,
            3 => self.casf,
            8..=11 => self.cgr[n - 8],
            _ => return None,
        })
    }

    fn set_control(&mut self, n: usize, v: u32) -> bool {
        match n {
            1 => self.con = v & 3,
            2 => self.cssf = v & 0xff,
            3 => self.casf = v,
            8..=11 => self.cgr[n - 8] = v,
            _ => return false,
        }
        self.con |= 1;
        true
    }
}

impl Cpu {
    /// Rd for a transfer to the core: r15 means the CPSR's flags.
    fn wmmx_to_core(&mut self, rd: usize, v: u32) {
        if rd == PC {
            self.n = v & 0x8000_0000 != 0;
            self.z = v & 0x4000_0000 != 0;
            self.c = v & 0x2000_0000 != 0;
            self.v = v & 0x1000_0000 != 0;
        } else {
            self.set_reg(rd, v);
        }
    }

    /// LDC/STC/MCRR/MRRC on coprocessor 0 or 1: WLDR/WSTR{B,H,W,D}, the control register forms
    /// (unconditional encodings), TMCRR/TMRRC.
    pub(super) fn wmmx_mem<B: Bus>(&mut self, bus: &mut B, instr: u32, was_t: bool, privileged: bool) -> Event {
        let cp1 = instr & 0x100 != 0;
        let two = instr >> 28 == 15;
        let p = instr & 0x0100_0000 != 0;
        let u = instr & 0x0080_0000 != 0;
        let nbit = instr & 0x0040_0000 != 0;
        let w = instr & 0x0020_0000 != 0;
        let l = instr & 0x0010_0000 != 0;
        let rn = ((instr >> 16) & 0xF) as usize;
        let rd = ((instr >> 12) & 0xF) as usize;
        if !p && !u && !w && nbit && !two {
            // TMCRR wRm, RdLo, RdHi / TMRRC RdLo, RdHi, wRm (coprocessor 0)
            if cp1 || instr & 0xF0 != 0 {
                return self.undefined(instr, was_t);
            }
            let wr = (instr & 0xF) as usize;
            let x = self.wmmx.as_mut().unwrap();
            if l {
                let v = x.r[wr];
                self.set_reg(rd, v as u32);
                self.set_reg(rn, (v >> 32) as u32);
            } else {
                let v = self.regs[rd] as u64 | (self.regs[rn] as u64) << 32;
                x.set(wr, v);
            }
            return Event::None;
        }
        // offsets: bytes for B/H, words for W/D and the control registers
        let control = two;
        if control && nbit {
            return self.undefined(instr, was_t);
        }
        let scale = if cp1 || control { 4 } else { 1 };
        let off = (instr & 0xFF) * scale;
        let base = if rn == PC { self.get_reg(PC, was_t, false) & !3 } else { self.regs[rn] };
        let moved = if u { base.wrapping_add(off) } else { base.wrapping_sub(off) };
        let ea = if p { moved } else { base };
        let x = self.wmmx.as_ref().unwrap();
        let size = if control || cp1 { if nbit { 8 } else { 4 } } else if nbit { 2 } else { 1 };
        if l {
            let mut v = 0u64;
            let mut k = 0;
            while k < size {
                let n = size.min(4);
                match self.load(bus, ea.wrapping_add(k), n, privileged) {
                    Ok(x) => v |= (x as u64) << (8 * k),
                    Err(f) => {
                        self.mem_err(ea.wrapping_add(k), false, f);
                        return Event::None;
                    }
                }
                k += n;
            }
            let xm = self.wmmx.as_mut().unwrap();
            if control {
                if !xm.set_control(rd, v as u32) {
                    return self.undefined(instr, was_t);
                }
            } else {
                xm.set(rd, v);
            }
        } else {
            let v = if control {
                match x.control(rd) {
                    Some(c) => c as u64,
                    None => return self.undefined(instr, was_t),
                }
            } else {
                x.r[rd]
            };
            let mut k = 0;
            while k < size {
                let n = size.min(4);
                if let Err(f) = self.store(bus, ea.wrapping_add(k), n, (v >> (8 * k)) as u32 & (mask(8 * n) as u32), privileged) {
                    self.mem_err(ea.wrapping_add(k), false, f);
                    return Event::None;
                }
                k += n;
            }
        }
        if w {
            self.regs[rn] = moved;
        }
        Event::None
    }

    /// CDP/MCR/MRC on coprocessor 0 or 1 (and TMIA, whose wRd spills into the coprocessor field).
    pub(super) fn wmmx_dp(&mut self, instr: u32, was_t: bool, two: bool) -> Event {
        if two {
            return self.undefined(instr, was_t);
        }
        let cp1 = instr & 0x100 != 0;
        let op1 = (instr >> 20) & 0xF;
        let crn = ((instr >> 16) & 0xF) as usize;
        let rd = ((instr >> 12) & 0xF) as usize;
        let op2 = (instr >> 5) & 7;
        let crm = (instr & 0xF) as usize;
        let ok = if instr & 0x10 == 0 {
            self.wmmx.as_mut().unwrap().cdp(cp1, op1, rd, crn, crm, op2).is_some()
        } else if instr & 0x0FF0_0E10 == 0x0E20_0010 {
            // TMIA, TMIAPH, TMIAxy: wRd (bits 8:5) += Rm (3:0) * Rs (15:12)
            let wrd = ((instr >> 5) & 0xF) as usize;
            let (vm, vs) = (self.regs[crm], self.regs[rd]);
            let add = match (instr >> 16) & 0xF {
                0x0 => (vm as i32 as i64) * (vs as i32 as i64),
                0x8 => (vm as i16 as i64) * (vs as i16 as i64) + ((vm >> 16) as i16 as i64) * ((vs >> 16) as i16 as i64),
                0xC..=0xF => {
                    let m = if instr & 0x2_0000 != 0 { vm >> 16 } else { vm };
                    let s = if instr & 0x1_0000 != 0 { vs >> 16 } else { vs };
                    (m as i16 as i64) * (s as i16 as i64)
                }
                _ => return self.undefined(instr, was_t),
            };
            let x = self.wmmx.as_mut().unwrap();
            let v = (x.r[wrd] as i64).wrapping_add(add) as u64;
            x.set(wrd, v);
            true
        } else {
            self.wmmx_xfer(instr, cp1, rd, crn, crm, op2)
        };
        if ok {
            Event::None
        } else {
            self.undefined(instr, was_t)
        }
    }

    fn wmmx_xfer(&mut self, instr: u32, cp1: bool, rd: usize, crn: usize, crm: usize, op2: u32) -> bool {
        let l = instr & 0x0010_0000 != 0;
        let ww = (instr >> 22) & 3;
        let x = self.wmmx.as_mut().unwrap();
        match (cp1, l) {
            (true, false) => {
                // TMCR wCx, Rd
                if (instr >> 21) & 7 != 0 || op2 != 0 || crm != 0 {
                    return false;
                }
                let v = self.regs[rd];
                x.set_control(crn, v)
            }
            (true, true) => {
                if (instr >> 21) & 7 == 0 && op2 == 0 && crm == 0 {
                    // TMRC Rd, wCx
                    match x.control(crn) {
                        Some(v) => {
                            self.wmmx_to_core(rd, v);
                            true
                        }
                        None => false,
                    }
                } else if crn == 3 && instr & 0x0030_0000 == 0x0010_0000 {
                    // TANDC / TORC / TEXTRC: wCASF's lane flags to the CPSR (Rd 15) or Rd
                    let f = x.casf;
                    let v = match op2 {
                        1 | 2 => {
                            let mut v = f;
                            let and = op2 == 1;
                            for s in [4, 8, 16].into_iter().skip(ww as usize) {
                                v = if and { v & (v << s) } else { v | (v << s) };
                            }
                            v & 0xF000_0000
                        }
                        3 if crm & 8 == 0 => {
                            let imm = crm as u32 & 7;
                            let sh = match ww {
                                0 => imm * 4,
                                1 => (imm & 3) * 8 + 4,
                                2 => (imm & 1) * 16 + 12,
                                _ => return false,
                            };
                            (f >> sh) << 28
                        }
                        _ => return false,
                    };
                    self.wmmx_to_core(rd, v);
                    true
                } else {
                    false
                }
            }
            (false, true) => {
                if instr & 0x0030_0000 != 0x0010_0000 {
                    return false;
                }
                let sz = size_of(ww);
                let a = x.r[crn];
                let v = match op2 {
                    1 if crm == 0 && sz < 64 => {
                        // TMOVMSK: the lanes' sign bits
                        let mut v = 0;
                        for i in 0..(64 / sz) as usize {
                            if get(a, sz, i) >> (sz - 1) != 0 {
                                v |= 1 << i;
                            }
                        }
                        v
                    }
                    3 if sz < 64 => {
                        // TEXTRM{U,S}: one lane to Rd
                        let i = (crm & 7) % (64 / sz) as usize;
                        if crm & 8 != 0 {
                            sget(a, sz, i) as u32
                        } else {
                            get(a, sz, i) as u32
                        }
                    }
                    _ => return false,
                };
                self.wmmx_to_core(rd, v);
                true
            }
            (false, false) => {
                // TBCST (bits 23:20 = 0100) and TINSR (0110): lane size in bits 7:6
                let sz = size_of((instr >> 6) & 3);
                if sz == 64 || instr & 0x20 != 0 {
                    return false;
                }
                let v = self.regs[rd] as u64;
                let mut r = x.r[crn];
                match (instr >> 20) & 0xF {
                    0x4 if crm == 0 => {
                        for i in 0..(64 / sz) as usize {
                            put(&mut r, sz, i, v);
                        }
                    }
                    0x6 if crm & 8 == 0 => put(&mut r, sz, (crm & 7) % (64 / sz) as usize, v),
                    _ => return false,
                }
                x.set(crn, r);
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_and_saturation() {
        let mut w = Wmmx::default();
        w.r[1] = 0x00ff_0080_7fff_8000;
        w.r[2] = 0x0001_0080_0001_ffff;
        // WADDSS.h: 0x7fff + 1 saturates, 0x8000 + -1 saturates
        w.cdp(true, 0b0111, 3, 1, 2, 4).unwrap();
        assert_eq!(w.r[3], 0x0100_0100_7fff_8000);
        assert_ne!(w.cssf, 0);
        // WADDUS.b: 0xff + 0x00, 0x80 + 0x80 -> 0xff
        w.r[4] = 0xff80;
        w.r[5] = 0x0080;
        w.cdp(true, 0b0001, 6, 4, 5, 4).unwrap();
        assert_eq!(w.r[6] & 0xffff, 0xffff);
        // WALIGNI #2
        w.r[7] = 0x8877_6655_4433_2211;
        w.r[8] = 0x0000_0000_0000_bbaa;
        w.cdp(false, 2, 9, 7, 8, 1).unwrap();
        assert_eq!(w.r[9], 0xbbaa_8877_6655_4433);
        // WUNPCKELUB (op2 7 = low half): bytes 0-3 to halfwords
        w.cdp(false, 0b0000, 10, 7, 0, 7).unwrap();
        assert_eq!(w.r[10], 0x0044_0033_0022_0011);
        // WUNPCKEHSB (op2 6 = high half, signed)
        w.cdp(false, 0b0010, 11, 7, 0, 6).unwrap();
        assert_eq!(w.r[11], 0xff88_0077_0066_0055);
        // WPACKHUS: halfwords to bytes, unsigned saturation
        w.r[12] = 0x0100_00ff_ffff_0010;
        w.cdp(false, 0b0101, 13, 12, 12, 4).unwrap();
        assert_eq!(w.r[13], 0xff_ff_00_10_ff_ff_00_10);
        // WSHUFH #0x1b reverses the halfwords
        w.r[14] = 0x4444_3333_2222_1111;
        w.cdp(true, 0x1, 15, 14, 0xb, 7).unwrap();
        assert_eq!(w.r[15], 0x1111_2222_3333_4444);
    }
}
