//! An AArch64 code buffer and the few instructions the JIT (cpu/jit.rs) emits. Executable
//! memory: on macOS a MAP_JIT mapping, made writable by the thread around each write
//! (pthread_jit_write_protect_np) and its instruction cache invalidated after
//! (sys_icache_invalidate); on Linux an anonymous read-write-execute mapping and the caches
//! cleaned and invalidated by line (DC CVAU, IC IVAU). Declared here directly: arm-core has no
//! dependencies.

#![allow(dead_code)]

use std::ffi::c_void;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}
#[cfg(target_os = "macos")]
extern "C" {
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

const PROT_RWX: i32 = 1 | 2 | 4;
#[cfg(target_os = "macos")]
const MAP_FLAGS: i32 = 0x0002 | 0x1000 | 0x0800; // MAP_PRIVATE | MAP_ANON | MAP_JIT
#[cfg(not(target_os = "macos"))]
const MAP_FLAGS: i32 = 0x02 | 0x20; // MAP_PRIVATE | MAP_ANONYMOUS

/// The executable buffer: code is appended; when full, everything is thrown away (reset).
pub struct CodeBuf {
    base: *mut u32,
    /// capacity and length, in instruction words
    cap: usize,
    len: usize,
}

// the buffer is only touched by the thread running the CPU
unsafe impl Send for CodeBuf {}

impl CodeBuf {
    pub fn new(bytes: usize) -> Option<CodeBuf> {
        // SAFETY: an anonymous mapping, unmapped in drop
        let p = unsafe { mmap(std::ptr::null_mut(), bytes, PROT_RWX, MAP_FLAGS, -1, 0) };
        if p as isize == -1 || p.is_null() {
            return None;
        }
        Some(CodeBuf { base: p as *mut u32, cap: bytes / 4, len: 0 })
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    pub fn room(&self) -> usize {
        self.cap - self.len
    }

    /// Copy `code` in; its address, or None when it doesn't fit (the caller resets).
    pub fn put(&mut self, code: &[u32]) -> Option<*const u8> {
        if code.len() > self.room() {
            return None;
        }
        // SAFETY: in bounds of the mapping; writable around the copy on macOS
        unsafe {
            let dst = self.base.add(self.len);
            #[cfg(target_os = "macos")]
            pthread_jit_write_protect_np(0);
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            #[cfg(target_os = "macos")]
            {
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(dst as *mut c_void, code.len() * 4);
            }
            #[cfg(not(target_os = "macos"))]
            flush_icache(dst as usize, code.len() * 4);
            self.len += code.len();
            Some(dst as *const u8)
        }
    }
}

impl Drop for CodeBuf {
    fn drop(&mut self) {
        // SAFETY: the mapping made in new
        unsafe { munmap(self.base as *mut c_void, self.cap * 4) };
    }
}

/// Clean the data cache and invalidate the instruction cache over [start, start+len), by line
/// (what __clear_cache does on aarch64 Linux).
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
fn flush_icache(start: usize, len: usize) {
    unsafe {
        let ctr: u64;
        std::arch::asm!("mrs {}, ctr_el0", out(reg) ctr);
        let dline = 4usize << ((ctr >> 16) & 15);
        let iline = 4usize << (ctr & 15);
        let end = start + len;
        let mut a = start & !(dline - 1);
        while a < end {
            std::arch::asm!("dc cvau, {}", in(reg) a);
            a += dline;
        }
        std::arch::asm!("dsb ish");
        let mut a = start & !(iline - 1);
        while a < end {
            std::arch::asm!("ic ivau, {}", in(reg) a);
            a += iline;
        }
        std::arch::asm!("dsb ish", "isb");
    }
}

#[cfg(all(not(target_os = "macos"), not(target_arch = "aarch64")))]
fn flush_icache(_start: usize, _len: usize) {}

/// AArch64 condition codes (the same numbers as ARM's)
pub type Cond = u32;
pub const AL: Cond = 14;

/// Shift kinds of the shifted-register forms (LSL, LSR, ASR, ROR as ARM numbers them)
pub const LSL: u32 = 0;
pub const LSR: u32 = 1;
pub const ASR: u32 = 2;
pub const ROR: u32 = 3;

/// An instruction stream being built, with labels patched at the end.
#[derive(Default)]
pub struct Asm {
    pub code: Vec<u32>,
    /// (index of a B.cond / B / CBZ word, label)
    fixups: Vec<(usize, usize, u8)>,
    labels: Vec<Option<usize>>,
}

impl Asm {
    pub fn new() -> Asm {
        Asm::default()
    }

    pub fn pos(&self) -> usize {
        self.code.len()
    }

    fn w(&mut self, ins: u32) {
        self.code.push(ins);
    }

    pub fn label(&mut self) -> usize {
        self.labels.push(None);
        self.labels.len() - 1
    }

    pub fn bind(&mut self, l: usize) {
        self.labels[l] = Some(self.code.len());
    }

    /// B.cond to a label (kind 0)
    pub fn b_cond(&mut self, cond: Cond, l: usize) {
        self.fixups.push((self.code.len(), l, 0));
        self.w(0x5400_0000 | cond);
    }

    /// B to a label (kind 1)
    pub fn b(&mut self, l: usize) {
        self.fixups.push((self.code.len(), l, 1));
        self.w(0x1400_0000);
    }

    /// CBNZ w(rt) to a label (kind 2)
    pub fn cbnz_w(&mut self, rt: u32, l: usize) {
        self.fixups.push((self.code.len(), l, 2));
        self.w(0x3500_0000 | rt);
    }

    /// CBZ w(rt) to a label (kind 2's form)
    pub fn cbz_w(&mut self, rt: u32, l: usize) {
        self.fixups.push((self.code.len(), l, 2));
        self.w(0x3400_0000 | rt);
    }

    /// TBNZ w(rt), #bit to a label (kind 3)
    pub fn tbnz_w(&mut self, rt: u32, bit: u32, l: usize) {
        self.fixups.push((self.code.len(), l, 3));
        self.w(0x3700_0000 | ((bit & 31) << 19) | rt);
    }

    /// patch the branches; the finished words
    pub fn finish(mut self) -> Vec<u32> {
        for (at, l, kind) in std::mem::take(&mut self.fixups) {
            let to = self.labels[l].expect("unbound label");
            let off = to as i64 - at as i64;
            self.code[at] |= match kind {
                0 | 2 => ((off as u32) & 0x7_ffff) << 5,
                3 => ((off as u32) & 0x3fff) << 5,
                _ => (off as u32) & 0x3ff_ffff,
            };
        }
        self.code
    }

    // ---- moves ----

    /// w(rd) = imm (MOVZ, MOVK)
    pub fn mov_imm_w(&mut self, rd: u32, imm: u32) {
        self.w(0x5280_0000 | ((imm & 0xffff) << 5) | rd);
        if imm >> 16 != 0 {
            self.w(0x72a0_0000 | ((imm >> 16) << 5) | rd);
        }
    }

    /// x(rd) = imm, 64-bit (MOVZ, MOVK ×3)
    pub fn mov_imm_x(&mut self, rd: u32, imm: u64) {
        self.w(0xd280_0000 | (((imm & 0xffff) as u32) << 5) | rd);
        for k in 1..4 {
            let part = ((imm >> (16 * k)) & 0xffff) as u32;
            if part != 0 {
                self.w(0xf280_0000 | (k << 21) | (part << 5) | rd);
            }
        }
    }

    /// w(rd) = w(rm) (ORR wd, wzr, wm)
    pub fn mov_w(&mut self, rd: u32, rm: u32) {
        self.w(0x2a00_03e0 | (rm << 16) | rd);
    }

    /// x(rd) = x(rm)
    pub fn mov_x(&mut self, rd: u32, rm: u32) {
        self.w(0xaa00_03e0 | (rm << 16) | rd);
    }

    // ---- loads and stores off a base register ----

    /// LDR w(rt), [x(rn), #off] (off a multiple of 4, < 16 KB)
    pub fn ldr_w(&mut self, rt: u32, rn: u32, off: u32) {
        debug_assert!(off % 4 == 0 && off < 16384);
        self.w(0xb940_0000 | ((off / 4) << 10) | (rn << 5) | rt);
    }

    pub fn str_w(&mut self, rt: u32, rn: u32, off: u32) {
        debug_assert!(off % 4 == 0 && off < 16384);
        self.w(0xb900_0000 | ((off / 4) << 10) | (rn << 5) | rt);
    }

    pub fn ldrb(&mut self, rt: u32, rn: u32, off: u32) {
        debug_assert!(off < 4096);
        self.w(0x3940_0000 | (off << 10) | (rn << 5) | rt);
    }

    pub fn strb(&mut self, rt: u32, rn: u32, off: u32) {
        debug_assert!(off < 4096);
        self.w(0x3900_0000 | (off << 10) | (rn << 5) | rt);
    }

    /// LDR x(rt), [x(rn), #off] (off a multiple of 8)
    pub fn ldr_x(&mut self, rt: u32, rn: u32, off: u32) {
        debug_assert!(off % 8 == 0 && off < 32768);
        self.w(0xf940_0000 | ((off / 8) << 10) | (rn << 5) | rt);
    }

    /// STP x(a), x(b), [sp, #-16]!
    pub fn push2(&mut self, a: u32, b: u32) {
        self.w(0xa9bf_0000 | (b << 10) | (31 << 5) | a);
    }

    /// LDP x(a), x(b), [sp], #16
    pub fn pop2(&mut self, a: u32, b: u32) {
        self.w(0xa8c1_0000 | (b << 10) | (31 << 5) | a);
    }

    // ---- arithmetic and logic, 32-bit, register operand shifted by an immediate ----

    /// op: 0 ADD, 1 ADDS, 2 SUB, 3 SUBS; shift LSL/LSR/ASR (not ROR)
    pub fn addsub(&mut self, op: u32, rd: u32, rn: u32, rm: u32, shift: u32, amount: u32) {
        let base = [0x0b00_0000u32, 0x2b00_0000, 0x4b00_0000, 0x6b00_0000][op as usize];
        self.w(base | (shift << 22) | (rm << 16) | ((amount & 31) << 10) | (rn << 5) | rd);
    }

    /// op: 0 AND, 1 ORR, 2 EOR, 3 ANDS; invert: BIC/ORN/EON/BICS; any shift incl. ROR
    pub fn logic(&mut self, op: u32, invert: bool, rd: u32, rn: u32, rm: u32, shift: u32, amount: u32) {
        let base = [0x0a00_0000u32, 0x2a00_0000, 0x4a00_0000, 0x6a00_0000][op as usize];
        self.w(base | (shift << 22) | ((invert as u32) << 21) | (rm << 16) | ((amount & 31) << 10) | (rn << 5) | rd);
    }

    /// ADC / ADCS / SBC / SBCS w(rd), w(rn), w(rm): op 0 ADC, 1 ADCS, 2 SBC, 3 SBCS
    pub fn adcsbc(&mut self, op: u32, rd: u32, rn: u32, rm: u32) {
        let base = [0x1a00_0000u32, 0x3a00_0000, 0x5a00_0000, 0x7a00_0000][op as usize];
        self.w(base | (rm << 16) | (rn << 5) | rd);
    }

    /// ROR w(rd), w(rs), #n (EXTR)
    pub fn ror_imm(&mut self, rd: u32, rs: u32, n: u32) {
        self.w(0x1380_0000 | (rs << 16) | ((n & 31) << 10) | (rs << 5) | rd);
    }

    /// UBFX w(rd), w(rn), #lsb, #width
    pub fn ubfx(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) {
        let imms = lsb + width - 1;
        self.w(0x5300_0000 | (lsb << 16) | (imms << 10) | (rn << 5) | rd);
    }

    /// CSET w(rd), cond
    pub fn cset(&mut self, rd: u32, cond: Cond) {
        // CSINC wd, wzr, wzr, invert(cond)
        self.w(0x1a9f_07e0 | ((cond ^ 1) << 12) | rd);
    }

    /// MRS x(rt), NZCV
    pub fn mrs_nzcv(&mut self, rt: u32) {
        self.w(0xd53b_4200 | rt);
    }

    /// MSR NZCV, x(rt)
    pub fn msr_nzcv(&mut self, rt: u32) {
        self.w(0xd51b_4200 | rt);
    }

    /// BFI w(rd), w(rn), #lsb, #width
    pub fn bfi(&mut self, rd: u32, rn: u32, lsb: u32, width: u32) {
        let immr = (32 - lsb) & 31;
        let imms = width - 1;
        self.w(0x3300_0000 | (immr << 16) | (imms << 10) | (rn << 5) | rd);
    }

    /// LSR w(rd), w(rn), #n (UBFM)
    pub fn lsr_imm(&mut self, rd: u32, rn: u32, n: u32) {
        self.w(0x5300_7c00 | ((n & 31) << 16) | (rn << 5) | rd);
    }

    /// LSR x(rd), x(rn), #n (64-bit)
    pub fn lsr_x_imm(&mut self, rd: u32, rn: u32, n: u32) {
        self.w(0xd340_fc00 | ((n & 63) << 16) | (rn << 5) | rd);
    }

    /// ADD x(rd), x(rn), x(rm), LSL #n
    pub fn add_x_lsl(&mut self, rd: u32, rn: u32, rm: u32, n: u32) {
        self.w(0x8b00_0000 | (rm << 16) | ((n & 63) << 10) | (rn << 5) | rd);
    }

    /// ADD x(rd), x(rn), w(rm), UXTW
    pub fn add_x_uxtw(&mut self, rd: u32, rn: u32, rm: u32) {
        self.w(0x8b20_4000 | (rm << 16) | (rn << 5) | rd);
    }

    /// AND w(rd), w(rn), #0xfffffc00 (a 1 KB page)
    pub fn and_page(&mut self, rd: u32, rn: u32) {
        self.w(0x1216_5400 | (rn << 5) | rd);
    }

    /// AND w(rd), w(rn), #1
    pub fn and1(&mut self, rd: u32, rn: u32) {
        self.w(0x1200_0000 | (rn << 5) | rd);
    }

    /// AND w(rd), w(rn), #3
    pub fn and3(&mut self, rd: u32, rn: u32) {
        self.w(0x1200_0400 | (rn << 5) | rd);
    }

    /// ORR w(rd), w(rn), #2 or #3
    pub fn orr_2_or_3(&mut self, rd: u32, rn: u32, three: bool) {
        self.w(if three { 0x3200_0400 } else { 0x321f_0000 } | (rn << 5) | rd);
    }

    /// LDR / STR / LDRB / STRB w(rt), [x(rn), w(rm), UXTW]
    pub fn mem_reg(&mut self, load: bool, byte: bool, rt: u32, rn: u32, rm: u32) {
        let base = match (load, byte) {
            (true, false) => 0xb860_4800u32,
            (false, false) => 0xb820_4800,
            (true, true) => 0x3860_4800,
            (false, true) => 0x3820_4800,
        };
        self.w(base | (rm << 16) | (rn << 5) | rt);
    }

    /// CMP w(rn), #0
    pub fn cmp_zero(&mut self, rn: u32) {
        self.w(0x7100_001f | (rn << 5));
    }

    /// ADD w(rd), w(rn), #imm (12 bits)
    pub fn add_imm_w(&mut self, rd: u32, rn: u32, imm: u32) {
        self.w(0x1100_0000 | ((imm & 0xfff) << 10) | (rn << 5) | rd);
    }

    /// SUB w(rd), w(rn), #imm (12 bits)
    pub fn sub_imm_w(&mut self, rd: u32, rn: u32, imm: u32) {
        self.w(0x5100_0000 | ((imm & 0xfff) << 10) | (rn << 5) | rd);
    }

    /// BR x(rn)
    pub fn br(&mut self, rn: u32) {
        self.w(0xd61f_0000 | (rn << 5));
    }

    /// BLR x(rn)
    pub fn blr(&mut self, rn: u32) {
        self.w(0xd63f_0000 | (rn << 5));
    }

    pub fn ret(&mut self) {
        self.w(0xd65f_03c0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// each emitter against llvm-mc's encoding of the same instruction
    #[test]
    fn encodings() {
        let mut a = Asm::new();
        a.mov_imm_w(5, 0xabcd_1234); // movz w5, #0x1234; movk w5, #0xabcd, lsl #16
        a.mov_w(1, 2);
        a.mov_x(1, 2);
        a.ldr_w(3, 19, 8);
        a.str_w(3, 19, 12);
        a.ldrb(4, 19, 70);
        a.strb(4, 19, 71);
        a.ldr_x(16, 20, 24);
        a.push2(19, 20);
        a.pop2(19, 20);
        a.addsub(0, 0, 1, 2, LSL, 3);
        a.addsub(1, 0, 1, 2, LSR, 4);
        a.addsub(2, 0, 1, 2, ASR, 5);
        a.addsub(3, 0, 1, 2, LSL, 0);
        a.logic(0, false, 0, 1, 2, ROR, 7);
        a.logic(1, false, 0, 1, 2, LSL, 1);
        a.logic(2, false, 0, 1, 2, LSL, 0);
        a.logic(3, false, 0, 1, 2, LSL, 0);
        a.logic(0, true, 0, 1, 2, LSL, 0);
        a.logic(1, true, 0, 31, 2, LSL, 0);
        a.adcsbc(0, 0, 1, 2);
        a.adcsbc(1, 0, 1, 2);
        a.adcsbc(2, 0, 1, 2);
        a.adcsbc(3, 0, 1, 2);
        a.ror_imm(0, 2, 5);
        a.ubfx(10, 2, 3, 1);
        a.cset(10, 0); // eq
        a.cset(10, 8); // hi
        a.mrs_nzcv(9);
        a.msr_nzcv(9);
        a.bfi(9, 10, 29, 1);
        a.bfi(9, 10, 31, 1);
        a.lsr_imm(10, 0, 31);
        a.cmp_zero(0);
        a.blr(16);
        a.ret();
        a.mov_imm_x(1, 0xbeef_0000_1234_5678);
        a.add_x_lsl(10, 10, 9, 4);
        a.and_page(12, 24);
        a.orr_2_or_3(12, 12, false);
        a.orr_2_or_3(12, 12, true);
        a.and3(13, 24);
        a.mem_reg(true, false, 0, 10, 24);
        a.mem_reg(false, false, 2, 10, 24);
        a.mem_reg(true, true, 0, 10, 24);
        a.mem_reg(false, true, 2, 10, 24);
        a.br(16);
        a.add_imm_w(21, 21, 7);
        a.sub_imm_w(9, 9, 16);
        a.add_x_uxtw(10, 10, 24);
        a.and1(10, 9);
        let want = [
            0x52824685u32, 0x72b579a5, 0x2a0203e1, 0xaa0203e1, 0xb9400a63, 0xb9000e63, 0x39411a64, 0x39011e64, 0xf9400e90, 0xa9bf53f3,
            0xa8c153f3, 0x0b020c20, 0x2b421020, 0x4b821420, 0x6b020020, 0x0ac21c20, 0x2a020420, 0x4a020020, 0x6a020020, 0x0a220020,
            0x2a2203e0, 0x1a020020, 0x3a020020, 0x5a020020, 0x7a020020, 0x13821440, 0x53030c4a, 0x1a9f17ea, 0x1a9f97ea, 0xd53b4209,
            0xd51b4209, 0x33030149, 0x33010149, 0x531f7c0a, 0x7100001f, 0xd63f0200, 0xd65f03c0, 0xd28acf01, 0xf2a24681, 0xf2f7dde1,
            0x8b09114a, 0x1216570c, 0x321f018c, 0x3200058c, 0x1200070d, 0xb8784940, 0xb8384942, 0x38784940, 0x38384942,
            0xd61f0200, 0x11001eb5, 0x51004129, 0x8b38414a, 0x1200012a,
        ];
        let got = a.finish();
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(*g, *w, "word {i}: {g:08x} != {w:08x}");
        }
        assert_eq!(got.len(), want.len());
    }

    #[test]
    fn runs_code() {
        // w0 = w0 + w1 * 8, then return
        let mut a = Asm::new();
        a.addsub(0, 0, 0, 1, LSL, 3);
        a.ret();
        let mut buf = CodeBuf::new(1 << 16).unwrap();
        let p = buf.put(&a.finish()).unwrap();
        let f: extern "C" fn(u32, u32) -> u32 = unsafe { std::mem::transmute(p) };
        assert_eq!(f(5, 3), 29);
        // TBNZ: 1 when bit 31 of w0 is set
        let mut a = Asm::new();
        let neg = a.label();
        a.tbnz_w(0, 31, neg);
        a.mov_imm_w(0, 0);
        a.ret();
        a.bind(neg);
        a.mov_imm_w(0, 1);
        a.ret();
        let p = buf.put(&a.finish()).unwrap();
        let f: extern "C" fn(u32) -> u32 = unsafe { std::mem::transmute(p) };
        assert_eq!((f(5), f(0x8000_0000), f(0xffff_fff0)), (0, 1, 1));
    }
}
