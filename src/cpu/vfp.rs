//! VFPv2, the ARM1136JF-S's floating point unit (coprocessors 10 and 11), for `Arch::V6`.
//! Scalar operation only: short vectors (FPSCR LEN > 0) are run as scalars, as nothing built
//! for the EABI uses them. Arithmetic rounds to nearest; conversions to integer honour FPSCR's
//! rounding mode (or round toward zero for the Z forms). Flush-to-zero (FZ) and default NaN
//! (DN) are modelled; the cumulative exception flags are not (no trapping either: the VFP is
//! always enabled, as EKA2's support code makes it look to user code).

use super::*;

const FPSID_ARM1136: u32 = 0x4101_20B4; // VFP11, as on the ARM1136JF-S r1
const FPSCR_FZ: u32 = 1 << 24;
const FPSCR_DN: u32 = 1 << 25;
const FPSCR_RMODE_SHIFT: u32 = 22;
/// FPSCR bits a guest can write: NZCV, DN, FZ, RMode, Stride, Len, the trap enables and the
/// cumulative flags
const FPSCR_MASK: u32 = 0xF3F7_9F9F;

#[derive(Clone, Debug)]
pub struct Vfp {
    /// s0-s31; d<n> is s<2n> (low word) and s<2n+1>
    pub s: [u32; 32],
    pub fpscr: u32,
    pub fpexc: u32,
}

impl Default for Vfp {
    fn default() -> Vfp {
        Vfp { s: [0; 32], fpscr: 0, fpexc: 0x4000_0000 }
    }
}

impl Vfp {
    pub fn d(&self, n: usize) -> u64 {
        self.s[2 * n] as u64 | (self.s[2 * n + 1] as u64) << 32
    }
    pub fn set_d(&mut self, n: usize, v: u64) {
        self.s[2 * n] = v as u32;
        self.s[2 * n + 1] = (v >> 32) as u32;
    }
}

fn flush32(v: f32, fz: bool) -> f32 {
    if fz && v.is_subnormal() {
        if v.is_sign_negative() { -0.0 } else { 0.0 }
    } else {
        v
    }
}
fn flush64(v: f64, fz: bool) -> f64 {
    if fz && v.is_subnormal() {
        if v.is_sign_negative() { -0.0 } else { 0.0 }
    } else {
        v
    }
}

/// The ARM rules for a NaN result: an operand's signalling NaN (quietened) first, then a quiet
/// NaN, in operand order; otherwise the default NaN.
fn nan32(ops: &[u32], dn: bool) -> u32 {
    if !dn {
        for &o in ops {
            if o & 0x7F80_0000 == 0x7F80_0000 && o & 0x007F_FFFF != 0 && o & 0x0040_0000 == 0 {
                return o | 0x0040_0000;
            }
        }
        for &o in ops {
            if o & 0x7F80_0000 == 0x7F80_0000 && o & 0x007F_FFFF != 0 {
                return o;
            }
        }
    }
    0x7FC0_0000
}
fn nan64(ops: &[u64], dn: bool) -> u64 {
    const EXP: u64 = 0x7FF0_0000_0000_0000;
    const FRAC: u64 = 0x000F_FFFF_FFFF_FFFF;
    const QUIET: u64 = 0x0008_0000_0000_0000;
    if !dn {
        for &o in ops {
            if o & EXP == EXP && o & FRAC != 0 && o & QUIET == 0 {
                return o | QUIET;
            }
        }
        for &o in ops {
            if o & EXP == EXP && o & FRAC != 0 {
                return o;
            }
        }
    }
    0x7FF8_0000_0000_0000
}

/// Round to an integer in FPSCR rounding mode `rm` (0 nearest even, 1 +inf, 2 -inf, 3 zero).
fn round(v: f64, rm: u32) -> f64 {
    match rm {
        0 => {
            let r = v.round();
            if (v - v.trunc()).abs() == 0.5 { 2.0 * (v / 2.0).round() } else { r }
        }
        1 => v.ceil(),
        2 => v.floor(),
        _ => v.trunc(),
    }
}

impl Cpu {
    fn fz(&self) -> bool {
        self.vfp.fpscr & FPSCR_FZ != 0
    }
    fn dn(&self) -> bool {
        self.vfp.fpscr & FPSCR_DN != 0
    }

    /// cp10/11 register transfers (MCR/MRC form) and data processing (CDP form).
    pub(super) fn vfp_dp(&mut self, instr: u32, was_t: bool) -> Event {
        let double = instr & 0x100 != 0;
        if instr & 0x10 != 0 {
            return self.vfp_transfer(instr, was_t, double);
        }
        let d_bit = (instr >> 22) & 1;
        let n_bit = (instr >> 7) & 1;
        let m_bit = (instr >> 5) & 1;
        let fd = (instr >> 12) & 0xF;
        let fn_ = (instr >> 16) & 0xF;
        let fm = instr & 0xF;
        let (sd, sn, sm) = ((fd << 1 | d_bit) as usize, (fn_ << 1 | n_bit) as usize, (fm << 1 | m_bit) as usize);
        let op = ((instr >> 20) & 0x8) | ((instr >> 19) & 0x4) | ((instr >> 19) & 0x2) | ((instr >> 6) & 0x1);
        let (fz, dn) = (self.fz(), self.dn());
        if op != 0xF {
            // p q r s = bits 23, 21, 20, 6. The multiply-accumulates are separate steps, as the
            // VFP11 does them: the product (rounded), a negation (which flips a NaN's sign
            // too), then the sum, each choosing a NaN by its own operand order.
            if op > 8 {
                return self.undefined(instr, was_t);
            }
            if double {
                let (n, m, d) = (self.vfp.d(fn_ as usize), self.vfp.d(fm as usize), self.vfp.d(fd as usize));
                let bin = |a: u64, b: u64, f: fn(f64, f64) -> f64| -> u64 {
                    let r = f(flush64(f64::from_bits(a), fz), flush64(f64::from_bits(b), fz));
                    if r.is_nan() { nan64(&[a, b], dn) } else { flush64(r, fz).to_bits() }
                };
                const NEG: u64 = 1 << 63;
                let mul = || bin(n, m, |a, b| a * b);
                let add = |a: u64, b: u64| bin(a, b, |a, b| a + b);
                let r = match op {
                    0 => add(d, mul()),
                    1 => add(d, mul() ^ NEG),
                    2 => add(d ^ NEG, mul()),
                    3 => add(d ^ NEG, mul() ^ NEG),
                    4 => mul(),
                    5 => mul() ^ NEG,
                    6 => add(n, m),
                    7 => bin(n, m, |a, b| a - b),
                    _ => bin(n, m, |a, b| a / b),
                };
                self.vfp.set_d(fd as usize, r);
            } else {
                let (n, m, d) = (self.vfp.s[sn], self.vfp.s[sm], self.vfp.s[sd]);
                let bin = |a: u32, b: u32, f: fn(f32, f32) -> f32| -> u32 {
                    let r = f(flush32(f32::from_bits(a), fz), flush32(f32::from_bits(b), fz));
                    if r.is_nan() { nan32(&[a, b], dn) } else { flush32(r, fz).to_bits() }
                };
                const NEG: u32 = 1 << 31;
                let mul = || bin(n, m, |a, b| a * b);
                let add = |a: u32, b: u32| bin(a, b, |a, b| a + b);
                self.vfp.s[sd] = match op {
                    0 => add(d, mul()),
                    1 => add(d, mul() ^ NEG),
                    2 => add(d ^ NEG, mul()),
                    3 => add(d ^ NEG, mul() ^ NEG),
                    4 => mul(),
                    5 => mul() ^ NEG,
                    6 => add(n, m),
                    7 => bin(n, m, |a, b| a - b),
                    _ => bin(n, m, |a, b| a / b),
                };
            }
            return Event::None;
        }

        // the extension space: the operation is in Fn and N
        let rm = (self.vfp.fpscr >> FPSCR_RMODE_SHIFT) & 3;
        match (fn_, n_bit) {
            (0, 0) | (0, 1) | (1, 0) | (1, 1) => {
                // FCPY, FABS, FNEG, FSQRT
                if double {
                    let a = self.vfp.d(fm as usize);
                    let r = match (fn_, n_bit) {
                        (0, 0) => a,
                        (0, 1) => a & !(1 << 63),
                        (1, 0) => a ^ (1 << 63),
                        _ => {
                            let v = flush64(f64::from_bits(a), fz).sqrt();
                            if v.is_nan() { nan64(&[a], dn) } else { v.to_bits() }
                        }
                    };
                    self.vfp.set_d(fd as usize, r);
                } else {
                    let a = self.vfp.s[sm];
                    self.vfp.s[sd] = match (fn_, n_bit) {
                        (0, 0) => a,
                        (0, 1) => a & !(1 << 31),
                        (1, 0) => a ^ (1 << 31),
                        _ => {
                            let v = flush32(f32::from_bits(a), fz).sqrt();
                            if v.is_nan() { nan32(&[a], dn) } else { v.to_bits() }
                        }
                    };
                }
            }
            (4, _) | (5, _) => {
                // FCMP(E), FCMP(E)Z: N Z C V into FPSCR
                let (a, b) = if double {
                    (flush64(f64::from_bits(self.vfp.d(fd as usize)), fz), if fn_ == 5 { 0.0 } else { flush64(f64::from_bits(self.vfp.d(fm as usize)), fz) })
                } else {
                    (
                        flush32(f32::from_bits(self.vfp.s[sd]), fz) as f64,
                        if fn_ == 5 { 0.0 } else { flush32(f32::from_bits(self.vfp.s[sm]), fz) as f64 },
                    )
                };
                let nzcv = if a.is_nan() || b.is_nan() {
                    0x3
                } else if a == b {
                    0x6
                } else if a < b {
                    0x8
                } else {
                    0x2
                };
                self.vfp.fpscr = (self.vfp.fpscr & 0x0FFF_FFFF) | (nzcv << 28);
            }
            (7, 1) => {
                // FCVTDS (cp10: single -> double), FCVTSD (cp11: double -> single)
                if double {
                    let a = self.vfp.d(fm as usize);
                    let v = flush64(f64::from_bits(a), fz);
                    self.vfp.s[sd] = if v.is_nan() {
                        if dn { 0x7FC0_0000 } else { ((a >> 63) as u32) << 31 | 0x7FC0_0000 | ((a >> 29) as u32 & 0x003F_FFFF) }
                    } else {
                        flush32(v as f32, fz).to_bits()
                    };
                } else {
                    let a = self.vfp.s[sm];
                    let v = flush32(f32::from_bits(a), fz);
                    let dd = (fd | d_bit << 4) as usize & 15;
                    let r = if v.is_nan() {
                        if dn { 0x7FF8_0000_0000_0000 } else { ((a >> 31) as u64) << 63 | 0x7FF8_0000_0000_0000 | ((a as u64 & 0x003F_FFFF) << 29) }
                    } else {
                        (v as f64).to_bits()
                    };
                    self.vfp.set_d(dd, r);
                }
            }
            (8, _) => {
                // FUITO / FSITO: a single-precision integer in Sm to Sd or Dd
                let i = self.vfp.s[sm];
                let v = if n_bit == 1 { i as i32 as f64 } else { i as f64 };
                if double {
                    self.vfp.set_d(fd as usize, v.to_bits());
                } else {
                    self.vfp.s[sd] = (v as f32).to_bits();
                }
            }
            (12, _) | (13, _) => {
                // FTOUI(Z) / FTOSI(Z): to an integer in Sd; Z = round toward zero
                let v = if double { flush64(f64::from_bits(self.vfp.d(fm as usize)), fz) } else { flush32(f32::from_bits(self.vfp.s[sm]), fz) as f64 };
                let r = round(v, if n_bit == 1 { 3 } else { rm });
                self.vfp.s[sd] = if fn_ == 13 {
                    if v.is_nan() { 0 } else { r.clamp(i32::MIN as f64, i32::MAX as f64) as i32 as u32 }
                } else if v.is_nan() {
                    0
                } else {
                    r.clamp(0.0, u32::MAX as f64) as u32
                };
            }
            _ => return self.undefined(instr, was_t),
        }
        Event::None
    }

    /// FMSR/FMRS, FMDLR/FMRDL, FMDHR/FMRDH, FMXR/FMRX (and FMSTAT).
    fn vfp_transfer(&mut self, instr: u32, was_t: bool, double: bool) -> Event {
        let read = instr & 0x0010_0000 != 0;
        let op1 = (instr >> 21) & 7;
        let rt = ((instr >> 12) & 0xF) as usize;
        let crn = ((instr >> 16) & 0xF) as usize;
        let n = ((instr >> 7) & 1) as usize;
        if instr & 0x6F != 0 {
            return self.undefined(instr, was_t);
        }
        match (double, op1) {
            (false, 0) => {
                let s = crn << 1 | n;
                if read {
                    let v = self.vfp.s[s];
                    self.set_reg(rt, v);
                } else {
                    self.vfp.s[s] = self.get_reg_external(rt);
                }
            }
            (true, 0) | (true, 1) => {
                let s = 2 * crn + op1 as usize;
                if read {
                    let v = self.vfp.s[s];
                    self.set_reg(rt, v);
                } else {
                    self.vfp.s[s] = self.get_reg_external(rt);
                }
            }
            (false, 7) => {
                if read {
                    let v = match crn {
                        0 => FPSID_ARM1136,
                        1 => self.vfp.fpscr,
                        8 => self.vfp.fpexc,
                        _ => return self.undefined(instr, was_t),
                    };
                    if rt == 15 && crn == 1 {
                        // FMSTAT: the FPSCR's flags to the CPSR's
                        self.n = v & 0x8000_0000 != 0;
                        self.z = v & 0x4000_0000 != 0;
                        self.c = v & 0x2000_0000 != 0;
                        self.v = v & 0x1000_0000 != 0;
                    } else {
                        self.set_reg(rt, v);
                    }
                } else {
                    let v = self.get_reg_external(rt);
                    match crn {
                        1 => self.vfp.fpscr = v & FPSCR_MASK,
                        8 => self.vfp.fpexc = v & 0xC000_0000 | 0x4000_0000 & v,
                        0 => {}
                        _ => return self.undefined(instr, was_t),
                    }
                }
            }
            _ => return self.undefined(instr, was_t),
        }
        Event::None
    }

    /// cp10/11 in the LDC/STC space: FMDRR/FMRRD, FMSRR/FMRRS (the MCRR/MRRC form), FLDS/FSTS,
    /// FLDD/FSTD and the multiples.
    pub(super) fn vfp_mem<B: Bus>(&mut self, bus: &mut B, instr: u32, was_t: bool) -> Event {
        let double = instr & 0x100 != 0;
        let p = instr & 0x0100_0000 != 0;
        let u = instr & 0x0080_0000 != 0;
        let w = instr & 0x0020_0000 != 0;
        let l = instr & 0x0010_0000 != 0;
        let rn = ((instr >> 16) & 0xF) as usize;
        let fd = ((instr >> 12) & 0xF) as usize;
        let d_bit = ((instr >> 22) & 1) as usize;
        let imm = instr & 0xFF;

        if !p && !u && !w {
            // two-register transfers: cond 1100 010L Rt2 Rt 101x 00M1 Vm
            if instr & 0x0040_0000 == 0 || instr & 0xD0 != 0x10 {
                return self.undefined(instr, was_t);
            }
            let (rt, rt2) = (fd, rn);
            let vm = (instr & 0xF) as usize;
            let (lo, hi) = if double { (2 * vm, 2 * vm + 1) } else { let s = vm << 1 | ((instr >> 5) & 1) as usize; (s, (s + 1) & 31) };
            if l {
                let (a, b) = (self.vfp.s[lo], self.vfp.s[hi]);
                self.regs[rt] = a;
                self.regs[rt2] = b;
            } else {
                self.vfp.s[lo] = self.regs[rt];
                self.vfp.s[hi] = self.regs[rt2];
            }
            return Event::None;
        }

        let base = if rn == 15 { self.get_reg(15, was_t, false) & !3 } else { self.regs[rn] };
        let first = if double { 2 * fd } else { fd << 1 | d_bit };
        if p && !w {
            // FLDS/FSTS, FLDD/FSTD: one register at Rn +/- imm * 4
            let ea = if u { base.wrapping_add(imm << 2) } else { base.wrapping_sub(imm << 2) };
            let words = if double { 2 } else { 1 };
            return self.vfp_xfer(bus, ea, first, words, l);
        }
        // the multiples: IA (P=0 U=1, W optional) or DB with writeback (P=1 U=0 W=1)
        if p == u || (p && !w) {
            return self.undefined(instr, was_t);
        }
        // FLDMX/FSTMX (odd count, doubles) move one extra format word that holds nothing
        let words = if double { imm & !1 } else { imm } as usize;
        let start = if u { base } else { base.wrapping_sub(imm << 2) };
        let ev = self.vfp_xfer(bus, start, first, words, l);
        if ev == Event::None && w && self.pending == Event::None {
            self.regs[rn] = if u { base.wrapping_add(imm << 2) } else { start };
        }
        ev
    }

    fn vfp_xfer<B: Bus>(&mut self, bus: &mut B, ea: u32, first: usize, words: usize, load: bool) -> Event {
        for i in 0..words {
            let a = ea.wrapping_add(4 * i as u32);
            let s = (first + i) & 31;
            if load {
                match self.v6_load(bus, a, 4, false) {
                    Ok(v) => self.vfp.s[s] = v,
                    Err(f) => {
                        self.mem_err(a, false, f);
                        return Event::None;
                    }
                }
            } else if let Err(f) = self.v6_store(bus, a, 4, self.vfp.s[s], false) {
                self.mem_err(a, false, f);
                return Event::None;
            }
        }
        Event::None
    }
}
