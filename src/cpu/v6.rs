//! The ARMv6 additions an ARM1136 has over the XScale's ARMv5TE, used only when the CPU's
//! architecture is `Arch::V6` (an XScale keeps treating these encodings as undefined):
//!
//! * the media instructions: parallel add and subtract (signed, unsigned, saturating, halving;
//!   with the GE flags), SEL, PKHBT/PKHTB, SSAT/USAT (and the 16-bit forms), the sign and zero
//!   extends with and without accumulate, REV/REV16/REVSH, USAD8/USADA8, and the dual and
//!   most-significant-word multiplies (SMLAD, SMLSD, SMLALD, SMLSLD, SMUAD, SMUSD, SMMLA, SMMLS,
//!   SMMUL);
//! * UMAAL; LDREX/STREX and the ARMv6K byte, halfword and doubleword forms; CLREX;
//! * CPS (a no-op in user mode), SETEND, the Thumb extends, REV forms, SETEND and CPS;
//! * unaligned word and halfword loads and stores (the U bit set, as EKA2 runs an ARM1136),
//!   and big-endian data when SETEND BE is in force;
//! * in high-level mode, the cp15 registers user code may touch: the thread ID registers (c13)
//!   and the cache and barrier operations (c7).

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    /// XScale: ARMv5TE (the Palm)
    V5te,
    /// ARM1136J(F)-S: ARMv6 with VFPv2 (the E72)
    V6,
}

fn sx8(v: u32) -> i32 {
    v as u8 as i8 as i32
}
fn sx16(v: u32) -> i32 {
    v as u16 as i16 as i32
}
fn sat_s(v: i64, bits: u32, q: &mut bool) -> u32 {
    let max = (1i64 << (bits - 1)) - 1;
    let min = -(1i64 << (bits - 1));
    if v > max {
        *q = true;
        max as u32
    } else if v < min {
        *q = true;
        min as u32
    } else {
        v as u32
    }
}
fn sat_u(v: i64, bits: u32, q: &mut bool) -> u32 {
    let max = if bits >= 32 { u32::MAX as i64 } else { (1i64 << bits) - 1 };
    if v > max {
        *q = true;
        max as u32
    } else if v < 0 {
        *q = true;
        0
    } else {
        v as u32
    }
}

impl Cpu {
    /// The unconditional space (cond 1111) an ARMv6 adds: CPS, SETEND, CLREX, SRS/RFE.
    /// None = not one of these (the caller carries on with ARMv5's).
    pub(super) fn v6_uncond(&mut self, instr: u32, was_t: bool) -> Option<Event> {
        if instr & 0xFFF1_FE20 == 0xF100_0000 {
            // CPS: changes the interrupt masks and mode in privileged modes, nothing in user mode
            if self.mode != MODE_USR {
                if instr & 0x0008_0000 != 0 {
                    let disable = instr & 0x0004_0000 != 0;
                    if instr & 0x80 != 0 {
                        self.i = disable;
                    }
                    if instr & 0x40 != 0 {
                        self.f = disable;
                    }
                }
                if instr & 0x0002_0000 != 0 {
                    self.switch_mode((instr & 0x1F) as u8);
                }
            }
            return Some(Event::None);
        }
        if instr & 0xFFFF_FDFF == 0xF101_0000 {
            self.e = instr & 0x200 != 0; // SETEND
            return Some(Event::None);
        }
        if instr == 0xF57F_F01F {
            self.excl = None; // CLREX
            return Some(Event::None);
        }
        if instr & 0xFE50_0000 == 0xF840_0000 || instr & 0xFE50_0000 == 0xF810_0000 {
            // SRS / RFE: privileged; nothing a user-mode guest may run
            return Some(self.undefined(instr, was_t));
        }
        None
    }

    /// A data access with ARMv6's rules: words and halfwords may be unaligned (done as single
    /// bytes, so a bus only ever sees aligned accesses), and SETEND BE byte-swaps the data.
    pub(super) fn v6_load<B: Bus>(&mut self, bus: &mut B, va: u32, size: u32, privileged: bool) -> Result<u32, u8> {
        let mut v = 0;
        if va & (size - 1) != 0 {
            for i in 0..size {
                v |= self.raw_load(bus, va.wrapping_add(i), 1, privileged)? << (8 * i);
            }
        } else {
            v = self.raw_load(bus, va, size, privileged)?;
        }
        Ok(if self.e { Self::swap(v, size) } else { v })
    }

    pub(super) fn v6_store<B: Bus>(&mut self, bus: &mut B, va: u32, size: u32, val: u32, privileged: bool) -> Result<(), u8> {
        let val = if self.e { Self::swap(val, size) } else { val };
        if va & (size - 1) != 0 {
            for i in 0..size {
                self.raw_store(bus, va.wrapping_add(i), 1, (val >> (8 * i)) & 0xFF, privileged)?;
            }
            Ok(())
        } else {
            self.raw_store(bus, va, size, val, privileged)
        }
    }

    fn raw_load<B: Bus>(&mut self, bus: &mut B, va: u32, size: u32, privileged: bool) -> Result<u32, u8> {
        let pa = self.translate(bus, va, size, false, privileged)?;
        bus.read(pa, size).ok_or(10)
    }

    fn raw_store<B: Bus>(&mut self, bus: &mut B, va: u32, size: u32, val: u32, privileged: bool) -> Result<(), u8> {
        let pa = self.translate(bus, va, size, true, privileged)?;
        if bus.write(pa, size, val) {
            Ok(())
        } else {
            Err(10)
        }
    }

    fn swap(v: u32, size: u32) -> u32 {
        match size {
            2 => (v as u16).swap_bytes() as u32,
            4 => v.swap_bytes(),
            _ => v,
        }
    }

    /// LDREX/STREX and the ARMv6K byte (B), halfword (H) and doubleword (D) forms:
    /// cond 0001 1 op(2) L Rn Rd 1111 1001 Rt. The monitor remembers the address LDREX tagged;
    /// STREX stores (and writes 0) only if it still holds that address, else writes 1.
    pub(super) fn v6_exclusive<B: Bus>(&mut self, bus: &mut B, instr: u32, was_t: bool, privileged: bool) -> Event {
        if instr & 0x0F00 != 0x0F00 {
            return self.undefined(instr, was_t);
        }
        let rn = ((instr >> 16) & 0xF) as usize;
        let rd = ((instr >> 12) & 0xF) as usize;
        let rt = (instr & 0xF) as usize;
        let size = match (instr >> 21) & 3 {
            0 => 4,
            1 => 8,
            2 => 1,
            _ => 2,
        };
        let ea = self.regs[rn];
        if ea & (size.min(4) - 1) != 0 || (size == 8 && ea & 7 != 0) {
            self.mem_err(ea, false, 1); // exclusives are always aligned
            return Event::None;
        }
        if instr & 0x0010_0000 != 0 {
            // load: Rt is bits 15:12
            let r = if size == 8 {
                self.v6_load(bus, ea, 4, privileged).and_then(|lo| Ok((lo, self.v6_load(bus, ea.wrapping_add(4), 4, privileged)?)))
            } else {
                self.v6_load(bus, ea, size, privileged).map(|v| (v, 0))
            };
            match r {
                Ok((lo, hi)) => {
                    self.regs[rd] = lo;
                    if size == 8 {
                        self.regs[(rd + 1) & 15] = hi;
                    }
                    self.excl = Some(ea);
                }
                Err(f) => self.mem_err(ea, false, f),
            }
        } else {
            // store: status Rd (15:12), value Rt (3:0)
            if self.excl == Some(ea) {
                let r = if size == 8 {
                    let hi = self.regs[(rt + 1) & 15];
                    self.v6_store(bus, ea, 4, self.regs[rt], privileged).and_then(|_| self.v6_store(bus, ea.wrapping_add(4), 4, hi, privileged))
                } else {
                    self.v6_store(bus, ea, size, self.regs[rt], privileged)
                };
                if let Err(f) = r {
                    self.mem_err(ea, false, f);
                    return Event::None;
                }
                self.regs[rd] = 0;
            } else {
                self.regs[rd] = 1;
            }
            self.excl = None;
        }
        Event::None
    }

    /// UMAAL RdLo, RdHi, Rn, Rm: RdHi:RdLo = Rn * Rm + RdLo + RdHi (cond 0000 0100 ... 1001).
    pub(super) fn v6_umaal(&mut self, instr: u32) -> Event {
        let hi = ((instr >> 16) & 0xF) as usize;
        let lo = ((instr >> 12) & 0xF) as usize;
        let rm = ((instr >> 8) & 0xF) as usize;
        let rn = (instr & 0xF) as usize;
        let r = self.regs[rn] as u64 * self.regs[rm] as u64 + self.regs[lo] as u64 + self.regs[hi] as u64;
        self.regs[lo] = r as u32;
        self.regs[hi] = (r >> 32) as u32;
        Event::None
    }

    /// The media space: cond 011x xxxx ... xxx1 xxxx.
    pub(super) fn v6_media(&mut self, instr: u32, was_t: bool) -> Event {
        let rn = ((instr >> 16) & 0xF) as usize;
        let rd = ((instr >> 12) & 0xF) as usize;
        let rs = ((instr >> 8) & 0xF) as usize;
        let rm = (instr & 0xF) as usize;
        let op1 = (instr >> 20) & 7;
        let op2 = (instr >> 5) & 7;
        let r = |c: &Cpu, i: usize| c.get_reg(i, was_t, false);
        match (instr >> 23) & 3 {
            0 => self.v6_parallel(instr, was_t),
            1 => {
                if op1 == 0 && instr & 0x20 == 0 {
                    // PKHBT / PKHTB
                    let sh = (instr >> 7) & 0x1F;
                    let (n, m) = (r(self, rn), r(self, rm));
                    self.regs[rd] = if instr & 0x40 == 0 {
                        (n & 0xFFFF) | ((m << sh) & 0xFFFF_0000)
                    } else {
                        let v = if sh == 0 { ((m as i32) >> 31) as u32 } else { ((m as i32) >> sh) as u32 };
                        (n & 0xFFFF_0000) | (v & 0xFFFF)
                    };
                    return Event::None;
                }
                if op1 & 2 == 2 && instr & 0x20 == 0 {
                    // SSAT / USAT, with LSL or ASR #n
                    let sh = (instr >> 7) & 0x1F;
                    let m = r(self, rm);
                    let v = if instr & 0x40 != 0 { ((m as i32) >> if sh == 0 { 31 } else { sh }) as i64 } else { (m << sh) as i32 as i64 };
                    let k = (instr >> 16) & 0x1F;
                    let mut q = self.q;
                    self.regs[rd] = if op1 & 4 == 0 { sat_s(v, k + 1, &mut q) } else { sat_u(v, k, &mut q) };
                    self.q = q;
                    return Event::None;
                }
                match (op1, op2) {
                    (2, 1) | (6, 1) => {
                        // SSAT16 / USAT16
                        let m = r(self, rm);
                        let k = (instr >> 16) & 0xF;
                        let mut q = self.q;
                        let (lo, hi) = (sx16(m) as i64, sx16(m >> 16) as i64);
                        let (a, b) = if op1 == 2 { (sat_s(lo, k + 1, &mut q), sat_s(hi, k + 1, &mut q)) } else { (sat_u(lo, k, &mut q), sat_u(hi, k, &mut q)) };
                        self.q = q;
                        self.regs[rd] = (a & 0xFFFF) | (b << 16);
                    }
                    (0, 5) => {
                        // SEL
                        let (n, m) = (r(self, rn), r(self, rm));
                        let mut v = 0;
                        for i in 0..4 {
                            let src = if self.ge & (1 << i) != 0 { n } else { m };
                            v |= src & (0xFF << (8 * i));
                        }
                        self.regs[rd] = v;
                    }
                    (3, 1) => self.regs[rd] = r(self, rm).swap_bytes(),
                    (3, 5) => {
                        let m = r(self, rm);
                        self.regs[rd] = ((m & 0x00FF_00FF) << 8) | ((m >> 8) & 0x00FF_00FF);
                    }
                    (7, 5) => {
                        let m = r(self, rm);
                        self.regs[rd] = (((m & 0xFF) << 8) | ((m >> 8) & 0xFF)) as u16 as i16 as i32 as u32;
                    }
                    (_, 3) => {
                        // the extends, rotated by 0, 8, 16 or 24; Rn = PC means no accumulate
                        let v = r(self, rm).rotate_right(((instr >> 10) & 3) * 8);
                        let acc = if rn == 15 { 0 } else { r(self, rn) };
                        self.regs[rd] = match op1 {
                            0 => {
                                let lo = (acc as i32).wrapping_add(sx8(v)) as u32 & 0xFFFF;
                                let hi = ((acc >> 16) as i32).wrapping_add(sx8(v >> 16)) as u32 & 0xFFFF;
                                lo | (hi << 16)
                            }
                            2 => acc.wrapping_add(sx8(v) as u32),
                            3 => acc.wrapping_add(sx16(v) as u32),
                            4 => {
                                let lo = acc.wrapping_add(v & 0xFF) & 0xFFFF;
                                let hi = (acc >> 16).wrapping_add((v >> 16) & 0xFF) & 0xFFFF;
                                lo | (hi << 16)
                            }
                            6 => acc.wrapping_add(v & 0xFF),
                            7 => acc.wrapping_add(v & 0xFFFF),
                            _ => return self.undefined(instr, was_t),
                        };
                    }
                    _ => return self.undefined(instr, was_t),
                }
                Event::None
            }
            2 => {
                // the multiplies: Rd is bits 19:16, Ra 15:12, Rm 11:8, Rn 3:0
                let (rd, ra) = (rn, rd);
                let (n, m) = (self.regs[rm], self.regs[rs]);
                match op1 {
                    0 | 4 => {
                        if op2 & 4 != 0 {
                            return self.undefined(instr, was_t);
                        }
                        let m = if op2 & 1 != 0 { m.rotate_right(16) } else { m };
                        let p1 = sx16(n) as i64 * sx16(m) as i64;
                        let p2 = sx16(n >> 16) as i64 * sx16(m >> 16) as i64;
                        let sum = if op2 & 2 == 0 { p1 + p2 } else { p1 - p2 };
                        if op1 == 0 {
                            let acc = if ra == 15 { 0 } else { self.regs[ra] as i32 as i64 };
                            let t = sum + acc;
                            if t != t as i32 as i64 {
                                self.q = true;
                            }
                            self.regs[rd] = t as u32;
                        } else {
                            // SMLALD / SMLSLD: RdHi = 19:16, RdLo = 15:12
                            let acc = ((self.regs[rd] as u64) << 32 | self.regs[ra] as u64) as i64;
                            let t = acc.wrapping_add(sum) as u64;
                            self.regs[ra] = t as u32;
                            self.regs[rd] = (t >> 32) as u32;
                        }
                    }
                    5 => {
                        // SMMLA / SMMLS / SMMUL, R = bit 5 rounds
                        let p = n as i32 as i64 * m as i32 as i64;
                        let acc = if ra == 15 { 0 } else { (self.regs[ra] as i32 as i64) << 32 };
                        let t = match op2 & 6 {
                            0 => acc.wrapping_add(p),
                            6 => acc.wrapping_sub(p),
                            _ => return self.undefined(instr, was_t),
                        };
                        let t = if op2 & 1 != 0 { t.wrapping_add(0x8000_0000) } else { t };
                        self.regs[rd] = (t >> 32) as u32;
                    }
                    _ => return self.undefined(instr, was_t),
                }
                Event::None
            }
            _ => {
                if op1 == 0 && op2 == 0 {
                    // USAD8 / USADA8 (Ra = PC: no accumulate)
                    let (rd, ra) = (rn, rd);
                    let (n, m) = (self.regs[rm], self.regs[rs]);
                    let mut s: u32 = if ra == 15 { 0 } else { self.regs[ra] };
                    for i in 0..4 {
                        let (a, b) = ((n >> (8 * i)) & 0xFF, (m >> (8 * i)) & 0xFF);
                        s = s.wrapping_add(a.abs_diff(b));
                    }
                    self.regs[rd] = s;
                    return Event::None;
                }
                self.undefined(instr, was_t)
            }
        }
    }

    /// Parallel add and subtract: op1 picks signed (1), saturating (2), halving (3), unsigned
    /// (5), unsigned saturating (6), unsigned halving (7); op2 the operation: ADD16, ASX, SAX,
    /// SUB16, ADD8, SUB8. The plain signed and unsigned forms set GE.
    fn v6_parallel(&mut self, instr: u32, was_t: bool) -> Event {
        let rn = ((instr >> 16) & 0xF) as usize;
        let rd = ((instr >> 12) & 0xF) as usize;
        let rm = (instr & 0xF) as usize;
        let op1 = (instr >> 20) & 7;
        let op2 = (instr >> 5) & 7;
        if op1 & 3 == 0 || matches!(op2, 5 | 6) || instr & 0xF00 != 0xF00 {
            return self.undefined(instr, was_t);
        }
        let (n, m) = (self.get_reg(rn, was_t, false), self.get_reg(rm, was_t, false));
        let signed = op1 & 4 == 0;
        // the lanes: (a, b, subtract?) with values widened to i64
        let lanes: Vec<(i64, i64, bool)> = {
            let h = |v: u32, i: u32| if signed { sx16(v >> (16 * i)) as i64 } else { ((v >> (16 * i)) & 0xFFFF) as i64 };
            let b = |v: u32, i: u32| if signed { sx8(v >> (8 * i)) as i64 } else { ((v >> (8 * i)) & 0xFF) as i64 };
            match op2 {
                0 => vec![(h(n, 0), h(m, 0), false), (h(n, 1), h(m, 1), false)],
                1 => vec![(h(n, 0), h(m, 1), true), (h(n, 1), h(m, 0), false)], // ASX
                2 => vec![(h(n, 0), h(m, 1), false), (h(n, 1), h(m, 0), true)], // SAX
                3 => vec![(h(n, 0), h(m, 0), true), (h(n, 1), h(m, 1), true)],
                4 => (0..4).map(|i| (b(n, i), b(m, i), false)).collect(),
                _ => (0..4).map(|i| (b(n, i), b(m, i), true)).collect(),
            }
        };
        let bits = if lanes.len() == 2 { 16 } else { 8 };
        let mut res = 0u32;
        let mut ge = 0u8;
        let mut q = false;
        for (i, &(a, b, sub)) in lanes.iter().enumerate() {
            let t = if sub { a - b } else { a + b };
            let v = match op1 & 3 {
                1 => {
                    // plain: GE per lane
                    let set = if signed { t >= 0 } else if sub { t >= 0 } else { t >= (1i64 << bits) };
                    if set {
                        ge |= if bits == 16 { 3 << (2 * i) } else { 1 << i };
                    }
                    t as u32
                }
                2 => {
                    if signed {
                        sat_s(t, bits, &mut q)
                    } else {
                        sat_u(t, bits, &mut q)
                    }
                }
                _ => (t >> 1) as u32,
            };
            res |= (v & ((1u32 << bits) - 1)) << (bits as usize * i);
        }
        if op1 & 3 == 1 {
            self.ge = ge;
        }
        self.regs[rd] = res;
        Event::None
    }

    /// Thumb's ARMv6 additions in the 1011 space: the extends (B2xx), REV forms (BAxx), SETEND
    /// (B65x) and CPS (B66x/B67x). None = not one of these.
    pub(super) fn v6_thumb(&mut self, it: u32) -> Option<Event> {
        let d = (it & 7) as usize;
        let m = self.regs[((it >> 3) & 7) as usize];
        match it & 0xFFC0 {
            0xB200 => self.regs[d] = sx16(m) as u32,
            0xB240 => self.regs[d] = sx8(m) as u32,
            0xB280 => self.regs[d] = m & 0xFFFF,
            0xB2C0 => self.regs[d] = m & 0xFF,
            0xBA00 => self.regs[d] = m.swap_bytes(),
            0xBA40 => self.regs[d] = ((m & 0x00FF_00FF) << 8) | ((m >> 8) & 0x00FF_00FF),
            0xBAC0 => self.regs[d] = (((m & 0xFF) << 8) | ((m >> 8) & 0xFF)) as u16 as i16 as i32 as u32,
            _ => {
                if it & 0xFFF7 == 0xB650 {
                    self.e = it & 8 != 0;
                } else if it & 0xFFE8 == 0xB660 {
                    if self.mode != MODE_USR {
                        let disable = it & 0x10 != 0;
                        if it & 2 != 0 {
                            self.i = disable;
                        }
                        if it & 1 != 0 {
                            self.f = disable;
                        }
                    }
                } else {
                    return None;
                }
            }
        }
        Some(Event::None)
    }

    /// cp15 from user mode on an ARM1136: the thread ID registers and the barrier and cache
    /// operations EKA2 lets user code issue. False = undefined.
    pub(super) fn v6_cp15_user(&mut self, read: bool, op1: u32, rx: usize, crn: u32, crm: u32, op2: u32) -> bool {
        match (read, op1, crn, crm, op2) {
            (true, 0, 13, 0, 2) => self.set_reg(rx, self.tls[0]),
            (true, 0, 13, 0, 3) => self.set_reg(rx, self.tls[1]),
            (false, 0, 13, 0, 2) => self.tls[0] = self.get_reg_external(rx),
            (false, 0, 7, 10, 4) | (false, 0, 7, 10, 5) | (false, 0, 7, 5, 4) => {} // DSB, DMB, flush prefetch
            (false, 0, 7, _, _) => {} // cache maintenance by MVA: nothing to do in a model
            _ => return false,
        }
        true
    }
}
