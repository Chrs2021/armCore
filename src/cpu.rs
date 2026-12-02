//! The XScale core (ARMv5TE): ARM and Thumb, the banked modes, exceptions, the MMU, the
//! instruction cache and coprocessor 15. Ported from uARM's CPU.c and cp15.c. Thumb is decoded
//! into the equivalent ARM instruction and run through the ARM path, as uARM does.
//!
//! Where uARM's behaviour differs from the architecture and Palm OS can't depend on it, this
//! follows the architecture: exceptions other than FIQ keep the F bit, MSR to the SPSR honours
//! its field mask, ADC/QSUB set V/Q from the real overflow, and an unmapped access raises an
//! external abort instead of hanging.

use crate::icache::Icache;
use crate::mmu::Mmu;
use crate::Bus;

mod block;
#[cfg(target_arch = "aarch64")]
mod jit;
mod v6;
mod vfp;
mod wmmx;

pub use block::{Blocks, BLOCK_MAX, CHAIN_MAX};
pub use v6::Arch;
pub use vfp::Vfp;
pub use wmmx::Wmmx;

pub const MODE_USR: u8 = 0x10;
pub const MODE_FIQ: u8 = 0x11;
pub const MODE_IRQ: u8 = 0x12;
pub const MODE_SVC: u8 = 0x13;
pub const MODE_ABT: u8 = 0x17;
pub const MODE_UND: u8 = 0x1B;
pub const MODE_SYS: u8 = 0x1F;

const SR_N: u32 = 0x8000_0000;
const SR_Z: u32 = 0x4000_0000;
const SR_C: u32 = 0x2000_0000;
const SR_V: u32 = 0x1000_0000;
const SR_Q: u32 = 0x0800_0000;
const SR_I: u32 = 0x80;
const SR_F: u32 = 0x40;
const SR_T: u32 = 0x20;

const VEC_UND: u32 = 0x04;
const VEC_SWI: u32 = 0x08;
const VEC_PABT: u32 = 0x0C;
const VEC_DABT: u32 = 0x10;
const VEC_IRQ: u32 = 0x18;
const VEC_FIQ: u32 = 0x1C;

const PC: usize = 15;
const LR: usize = 14;
const SP: usize = 13;

pub const CPUID_PXA270: u32 = 0x6905_4117; // XScale core, PXA27x stepping C0

#[derive(Clone, Copy, Default)]
struct Banked {
    r13: u32,
    r14: u32,
    spsr: u32,
}

/// What the run loop should know after a step.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Event {
    None,
    /// an undefined instruction was taken (logged); in high-level mode, PC is left on it
    Undefined(u32),
    /// high-level mode: a SWI with this immediate (an executive call); PC is past it
    Swi(u32),
    /// high-level mode: a fetch or data access faulted at `addr`; PC is left on the instruction
    Fault { addr: u32, fetch: bool },
}

pub struct Cpu {
    pub regs: [u32; 16],
    pub spsr: u32,
    n: bool,
    z: bool,
    c: bool,
    v: bool,
    q: bool,
    pub t: bool,
    i: bool,
    f: bool,
    pub mode: u8,
    pub cur_pc: u32,
    bank_usr: Banked,
    bank_svc: Banked,
    bank_abt: Banked,
    bank_und: Banked,
    bank_irq: Banked,
    bank_fiq: Banked,
    extra: [u32; 5],
    pub cpar: u16,
    pub vector_base: u32,
    pub pid: u32,
    // cp15
    control: u32,
    ttb: u32,
    pub fsr: u32,
    pub far: u32,
    acp: u32,
    mmu_switch_cy: u32,
    cpuid: u32,
    cache_id: u32,
    pub mmu: Mmu,
    pub icache: Icache,
    /// print undefined instructions to stderr
    pub log_undefined: bool,
    /// V5te (XScale) or V6 (ARM1136: the ARMv6 instructions, unaligned access, VFPv2)
    pub arch: Arch,
    /// high-level mode: SWIs, faults and undefined instructions stop the step as events for a
    /// host kernel instead of taking the exception vectors; fetches bypass the instruction cache
    pub hle: bool,
    /// ARMv6 CPSR: the GE flags (bits 19:16) and E, big-endian data (bit 9)
    pub ge: u8,
    pub e: bool,
    /// the exclusive monitor: the address LDREX tagged
    pub excl: Option<u32>,
    /// cp15 c13 thread ID registers: user read/write, user read-only
    pub tls: [u32; 2],
    pub vfp: Vfp,
    /// iWMMXt on coprocessors 0 and 1 (the PXA27x), when present; XScale only
    pub wmmx: Option<Box<Wmmx>>,
    pending: Event,
    /// the block cache, when on (block.rs: run_block)
    blocks: Option<Box<block::Blocks>>,
    /// bumped by whatever can change the code a fetch sees: an instruction-cache invalidate,
    /// a TLB flush, the page table, domains or control register, the MMU switch, a reset
    code_gen: u32,
    /// bumped by whatever can change a data access's translation: code_gen's causes, the
    /// domains, the control register, the process ID (the JIT's memory tables follow it)
    mem_gen: u32,
    /// what moved code_gen, by cause: reset, MMU switch, page table, the whole instruction
    /// cache invalidated, a TLB flush
    pub gen_causes: [u64; 5],
}

impl Cpu {
    pub fn new(pc: u32, cpuid: u32, cache_id: u32) -> Cpu {
        let mut cpu = Cpu {
            regs: [0; 16],
            spsr: 0,
            n: false,
            z: false,
            c: false,
            v: false,
            q: false,
            t: false,
            i: true,
            f: true,
            mode: MODE_SVC,
            cur_pc: 0,
            bank_usr: Banked::default(),
            bank_svc: Banked::default(),
            bank_abt: Banked::default(),
            bank_und: Banked::default(),
            bank_irq: Banked::default(),
            bank_fiq: Banked::default(),
            extra: [0; 5],
            cpar: 0,
            vector_base: 0,
            pid: 0,
            control: 0x0000_4072,
            ttb: 0,
            fsr: 0,
            far: 0,
            acp: 0,
            mmu_switch_cy: 0,
            cpuid,
            cache_id,
            mmu: Mmu::new(),
            icache: Icache::new(),
            log_undefined: true,
            arch: Arch::V5te,
            hle: false,
            ge: 0,
            e: false,
            excl: None,
            tls: [0; 2],
            vfp: Vfp::default(),
            wmmx: None,
            pending: Event::None,
            blocks: None,
            code_gen: 0,
            mem_gen: 0,
            gen_causes: [0; 5],
        };
        cpu.reset(pc);
        cpu
    }

    /// An ARM1136J(F)-S in user mode at `pc` (bit 0 set for Thumb) under a high-level kernel:
    /// the E72. MMU off, alignment checking off (unaligned access on), VFP enabled.
    pub fn new_arm1136_user(pc: u32) -> Cpu {
        let mut cpu = Cpu::new(pc & !1, 0x4107_B364, 0);
        cpu.arch = Arch::V6;
        cpu.hle = true;
        cpu.log_undefined = false;
        cpu.control &= !2;
        cpu.i = false;
        cpu.f = false;
        cpu.switch_mode(MODE_USR);
        cpu.set_pc(pc);
        cpu
    }

    /// Load a whole CPSR (a host kernel switching threads): flags, GE, E, T and mode.
    pub fn set_cpsr(&mut self, v: u32) {
        self.set_psr_hi8(v);
        self.ge = ((v >> 16) & 0xF) as u8;
        self.e = v & 0x200 != 0;
        self.set_psr_lo8(v);
    }

    /// Reset as uARM does on a wake from sleep: interrupts off, supervisor mode, MMU off.
    pub fn reset(&mut self, pc: u32) {
        self.i = true;
        self.f = true;
        self.switch_mode(MODE_SVC);
        self.set_pc(pc);
        self.mmu.reset();
        self.control = 0x0000_4072;
        self.vector_base = 0;
        self.mmu_switch_cy = 0;
        self.icache.inval();
        self.code_gen = self.code_gen.wrapping_add(1);
                self.mem_gen = self.mem_gen.wrapping_add(1);
                self.gen_causes[0] += 1;
    }

    pub fn cpsr(&self) -> u32 {
        let mut r = self.mode as u32;
        if self.n {
            r |= SR_N;
        }
        if self.z {
            r |= SR_Z;
        }
        if self.c {
            r |= SR_C;
        }
        if self.v {
            r |= SR_V;
        }
        if self.q {
            r |= SR_Q;
        }
        if self.t {
            r |= SR_T;
        }
        if self.i {
            r |= SR_I;
        }
        if self.f {
            r |= SR_F;
        }
        r | (self.ge as u32) << 16 | (self.e as u32) << 9
    }

    fn set_pc(&mut self, pc: u32) {
        self.regs[PC] = pc & !1;
        self.t = pc & 1 != 0;
        if !self.t && pc & 2 != 0 {
            // uARM stops here; the architecture makes it unpredictable
            self.regs[PC] &= !3;
        }
    }

    #[inline(always)]
    fn get_reg(&self, r: usize, was_t: bool, special_pc: bool) -> u32 {
        let mut v = self.regs[r];
        if r == PC {
            v = v.wrapping_add(if was_t { 2 } else { 4 });
            if was_t && special_pc {
                v &= !3;
            }
        }
        v
    }

    #[inline(always)]
    fn set_reg(&mut self, r: usize, v: u32) {
        if r == PC {
            self.set_pc(v);
        } else {
            self.regs[r] = v;
        }
    }

    fn bank(&mut self, mode: u8) -> &mut Banked {
        match mode {
            MODE_USR | MODE_SYS => &mut self.bank_usr,
            MODE_FIQ => &mut self.bank_fiq,
            MODE_IRQ => &mut self.bank_irq,
            MODE_SVC => &mut self.bank_svc,
            MODE_ABT => &mut self.bank_abt,
            MODE_UND => &mut self.bank_und,
            // an invalid mode: uARM aborts; treat as supervisor
            _ => &mut self.bank_svc,
        }
    }

    fn bank_id(mode: u8) -> u8 {
        match mode {
            MODE_USR | MODE_SYS => 0,
            MODE_FIQ => 1,
            MODE_IRQ => 2,
            MODE_ABT => 4,
            MODE_UND => 5,
            _ => 3,
        }
    }

    fn switch_mode(&mut self, new: u8) {
        let cur = self.mode;
        if cur == new {
            return;
        }
        if cur == MODE_FIQ || new == MODE_FIQ {
            for i in 0..5 {
                std::mem::swap(&mut self.extra[i], &mut self.regs[i + 8]);
            }
        }
        if Self::bank_id(cur) != Self::bank_id(new) {
            let (sp, lr, spsr) = (self.regs[SP], self.regs[LR], self.spsr);
            let save = self.bank(cur);
            save.r13 = sp;
            save.r14 = lr;
            save.spsr = spsr;
            let get = *self.bank(new);
            self.regs[SP] = get.r13;
            self.regs[LR] = get.r14;
            self.spsr = get.spsr;
        }
        self.mode = new;
    }

    fn set_psr_lo8(&mut self, val: u32) {
        self.switch_mode((val & 0x1F) as u8);
        self.t = val & SR_T != 0;
        self.f = val & SR_F != 0;
        self.i = val & SR_I != 0;
    }

    fn set_psr_hi8(&mut self, val: u32) {
        self.n = val & SR_N != 0;
        self.z = val & SR_Z != 0;
        self.c = val & SR_C != 0;
        self.v = val & SR_V != 0;
        self.q = val & SR_Q != 0;
    }

    fn exception(&mut self, vector: u32, lr: u32, mode: u8, mask_f: bool) {
        let spsr = self.cpsr();
        let mut bits = mode as u32 | SR_I;
        if mask_f || (self.f && !crate::compat()) {
            bits |= SR_F;
        }
        self.set_psr_lo8(bits);
        self.spsr = spsr;
        self.regs[LR] = lr;
        self.regs[PC] = self.vector_base.wrapping_add(vector);
    }

    fn mem_err(&mut self, mut addr: u32, instr_fetch: bool, fsr: u8) {
        if self.hle {
            self.regs[PC] = self.cur_pc;
            self.pending = Event::Fault { addr, fetch: instr_fetch };
            return;
        }
        if addr < 0x0200_0000 {
            addr |= self.pid;
        }
        self.far = addr;
        self.fsr = fsr as u32;
        if instr_fetch {
            self.exception(VEC_PABT, self.cur_pc.wrapping_add(4), MODE_ABT, false);
        } else {
            self.exception(VEC_DABT, self.cur_pc.wrapping_add(8), MODE_ABT, false);
        }
    }

    fn undefined(&mut self, instr: u32, was_t: bool) -> Event {
        if self.log_undefined {
            eprintln!("undefined instruction 0x{:08x} at 0x{:08x}, CPSR 0x{:08x}", instr, self.cur_pc, self.cpsr());
        }
        if self.hle {
            self.regs[PC] = self.cur_pc;
            return Event::Undefined(instr);
        }
        self.exception(VEC_UND, self.cur_pc.wrapping_add(if was_t { 2 } else { 4 }), MODE_UND, false);
        Event::Undefined(instr)
    }

    /// Translate a data access; sizes 1, 2, 4 and 8 (LDRD/STRD). A misaligned access faults
    /// while cp15's A bit is set (uARM always faults); with it clear, ARMv5 uses the aligned
    /// address (and LDR rotates the word, see `load_rotated`).
    #[inline(always)]
    fn translate<B: Bus>(&mut self, bus: &mut B, mut va: u32, size: u32, write: bool, privileged: bool) -> Result<u32, u8> {
        if va & (size - 1) != 0 {
            if self.control & 2 != 0 || (size == 8 && va & 3 != 0) || crate::compat() {
                return Err(1);
            }
            va &= !(size.min(4) - 1);
        }
        if va < 0x0200_0000 {
            va |= self.pid;
        }
        Ok(self.mmu.translate(bus, va, privileged, write)?.pa)
    }

    fn load<B: Bus>(&mut self, bus: &mut B, va: u32, size: u32, privileged: bool) -> Result<u32, u8> {
        if self.arch == Arch::V6 && (2..=4).contains(&size) && (va & (size - 1) != 0 || self.e) {
            return self.v6_load(bus, va, size, privileged);
        }
        let pa = self.translate(bus, va, size, false, privileged)?;
        bus.read(pa, size).ok_or(10)
    }

    /// LDR: a misaligned word (alignment checking off) is the aligned word rotated right.
    fn load_rotated<B: Bus>(&mut self, bus: &mut B, va: u32, privileged: bool) -> Result<u32, u8> {
        let v = self.load(bus, va, 4, privileged)?;
        if self.arch == Arch::V6 {
            return Ok(v); // ARMv6 with U set: a real unaligned load, no rotation
        }
        Ok(v.rotate_right(8 * (va & 3)))
    }

    fn store<B: Bus>(&mut self, bus: &mut B, va: u32, size: u32, val: u32, privileged: bool) -> Result<(), u8> {
        if self.arch == Arch::V6 && (2..=4).contains(&size) && (va & (size - 1) != 0 || self.e) {
            return self.v6_store(bus, va, size, val, privileged);
        }
        let pa = self.translate(bus, va, size, true, privileged)?;
        if bus.write(pa, size, val) {
            Ok(())
        } else {
            Err(10)
        }
    }

    /// Read guest virtual memory for a debugger or a host-side helper.
    pub fn peek<B: Bus>(&mut self, bus: &mut B, va: u32, size: u32) -> Option<u32> {
        self.load(bus, va, size, true).ok()
    }

    /// One instruction, after taking a pending interrupt.
    pub fn step<B: Bus>(&mut self, bus: &mut B) -> Event {
        if self.hle {
            let ev = if self.t { self.step_thumb(bus) } else { self.step_arm(bus) };
            if self.pending != Event::None {
                return std::mem::replace(&mut self.pending, Event::None);
            }
            return ev;
        }
        if bus.fiq() && !self.f {
            self.exception(VEC_FIQ, self.regs[PC].wrapping_add(4), MODE_FIQ, true);
        } else if bus.irq() && !self.i {
            self.exception(VEC_IRQ, self.regs[PC].wrapping_add(4), MODE_IRQ, false);
        }

        // the MMU switches a cycle late
        if self.mmu_switch_cy != 0 {
            self.mmu_switch_cy -= 1;
            if self.mmu_switch_cy == 0 {
                let ttb = if self.control & 1 != 0 { Some(self.ttb) } else { None };
                self.mmu.set_ttb(ttb);
                self.code_gen = self.code_gen.wrapping_add(1);
                self.mem_gen = self.mem_gen.wrapping_add(1);
                self.gen_causes[1] += 1;
            }
        }

        if self.t {
            self.step_thumb(bus)
        } else {
            self.step_arm(bus)
        }
    }

    fn step_arm<B: Bus>(&mut self, bus: &mut B) -> Event {
        let privileged = self.mode != MODE_USR;
        let pc = self.regs[PC];
        self.cur_pc = pc;
        let fetch = if pc < 0x0200_0000 { pc | self.pid } else { pc };
        let got = if self.hle { bus.read(pc, 4).ok_or(10) } else { self.icache.fetch(&mut self.mmu, bus, fetch, 4, privileged) };
        match got {
            Err(fsr) => {
                self.mem_err(pc, true, fsr);
                Event::None
            }
            Ok(instr) => {
                self.regs[PC] = pc.wrapping_add(4);
                self.exec(bus, instr, false, privileged, false)
            }
        }
    }

    #[inline(always)]
    fn cond_passes(&self, cond: u32) -> bool {
        match cond {
            0 => self.z,
            1 => !self.z,
            2 => self.c,
            3 => !self.c,
            4 => self.n,
            5 => !self.n,
            6 => self.v,
            7 => !self.v,
            8 => self.c && !self.z,
            9 => !self.c || self.z,
            10 => self.n == self.v,
            11 => self.n != self.v,
            12 => !self.z && self.n == self.v,
            13 => self.z || self.n != self.v,
            _ => true,
        }
    }

    /// Addressing mode 1: the shifter operand and its carry.
    #[inline(always)]
    fn shifter(&self, instr: u32, was_t: bool, special_pc: bool) -> (u32, bool) {
        let mut co = self.c;
        let mut ret;
        if instr & 0x0200_0000 != 0 {
            let rot = (instr >> 7) & 0x1E;
            ret = (instr & 0xFF).rotate_right(rot);
            if rot != 0 {
                co = ret & 0x8000_0000 != 0;
            }
            return (ret, co);
        }
        let kind = (instr >> 5) & 3;
        ret = self.get_reg((instr & 0x0F) as usize, was_t, special_pc);
        if instr & 0x10 != 0 {
            let a = self.regs[((instr >> 8) & 0x0F) as usize] & 0xFF;
            if a != 0 {
                match kind {
                    0 => {
                        if a < 32 {
                            co = (ret >> (32 - a)) & 1 != 0;
                            ret <<= a;
                        } else if a == 32 {
                            co = ret & 1 != 0;
                            ret = 0;
                        } else {
                            co = false;
                            ret = 0;
                        }
                    }
                    1 => {
                        if a < 32 {
                            co = (ret >> (a - 1)) & 1 != 0;
                            ret >>= a;
                        } else if a == 32 {
                            co = ret >> 31 != 0;
                            ret = 0;
                        } else {
                            co = false;
                            ret = 0;
                        }
                    }
                    2 => {
                        if a < 32 {
                            co = (ret >> (a - 1)) & 1 != 0;
                            ret = ((ret as i32) >> a) as u32;
                        } else if ret & 0x8000_0000 != 0 {
                            co = true;
                            ret = 0xFFFF_FFFF;
                        } else {
                            co = false;
                            ret = 0;
                        }
                    }
                    _ => {
                        let a = a & 0x1F;
                        if a == 0 {
                            co = ret >> 31 != 0;
                        } else {
                            co = (ret >> (a - 1)) & 1 != 0;
                            ret = ret.rotate_right(a);
                        }
                    }
                }
            }
        } else {
            let a = (instr >> 7) & 0x1F;
            match kind {
                0 => {
                    if a != 0 {
                        co = (ret >> (32 - a)) & 1 != 0;
                        ret <<= a;
                    }
                }
                1 => {
                    if a == 0 {
                        co = ret >> 31 != 0;
                        ret = 0;
                    } else {
                        co = (ret >> (a - 1)) & 1 != 0;
                        ret >>= a;
                    }
                }
                2 => {
                    if a == 0 {
                        co = ret & 0x8000_0000 != 0;
                        ret = if co { 0xFFFF_FFFF } else { 0 };
                    } else {
                        co = (ret >> (a - 1)) & 1 != 0;
                        ret = ((ret as i32) >> a) as u32;
                    }
                }
                _ => {
                    if a == 0 {
                        let old_c = co;
                        co = ret & 1 != 0;
                        ret = (ret >> 1) | if old_c { 0x8000_0000 } else { 0 };
                    } else {
                        co = (ret >> (a - 1)) & 1 != 0;
                        ret = ret.rotate_right(a);
                    }
                }
            }
        }
        (ret, co)
    }

    fn set_psr(&mut self, mask: u32, privileged: bool, spsr: bool, val: u32) {
        if spsr && crate::compat() {
            self.spsr = val;
        } else if spsr {
            let mut m = 0u32;
            for byte in 0..4 {
                if mask & (1 << byte) != 0 {
                    m |= 0xFF << (8 * byte);
                }
            }
            self.spsr = (self.spsr & !m) | (val & m);
        } else {
            if privileged && mask & 1 != 0 {
                self.set_psr_lo8(val);
            }
            if mask & 8 != 0 {
                self.set_psr_hi8(val);
            }
            if self.arch == Arch::V6 {
                if mask & 4 != 0 {
                    self.ge = ((val >> 16) & 0xF) as u8;
                }
                if mask & 2 != 0 {
                    self.e = val & 0x200 != 0;
                }
            }
        }
    }

    fn saturate(v: i64, q: &mut bool) -> u32 {
        if v > i32::MAX as i64 {
            *q = true;
            i32::MAX as u32
        } else if v < i32::MIN as i64 {
            *q = true;
            i32::MIN as u32
        } else {
            v as u32
        }
    }

    fn exec<B: Bus>(&mut self, bus: &mut B, instr: u32, was_t: bool, mut privileged: bool, special_pc: bool) -> Event {
        let cond = instr >> 28;
        if cond == 15 {
            if self.arch == Arch::V6 {
                if let Some(ev) = self.v6_uncond(instr, was_t) {
                    return ev;
                }
            }
            match (instr >> 24) & 0x0F {
                5 | 7 => {
                    if instr & 0x0D70_F000 == 0x0550_F000 {
                        return Event::None; // PLD
                    }
                    return self.undefined(instr, was_t);
                }
                10 | 11 => return self.branch(instr, was_t, true),
                12 | 13 => return self.coproc_mem(bus, instr, was_t, privileged),
                14 => return self.coproc_dp(bus, instr, was_t, privileged, true),
                _ => return self.undefined(instr, was_t),
            }
        } else if cond != 14 && !self.cond_passes(cond) {
            return Event::None;
        }
        let rd = ((instr >> 12) & 0x0F) as usize;
        let rn = ((instr >> 16) & 0x0F) as usize;
        let rm = (instr & 0x0F) as usize;
        let rs = ((instr >> 8) & 0x0F) as usize;

        match (instr >> 24) & 0x0F {
            0 | 1 => {
                if instr & 0x90 == 0x90 {
                    if instr & 0x60 == 0 {
                        if instr & 0x0100_0000 != 0 {
                            if self.arch == Arch::V6 && instr & 0x0080_0000 != 0 {
                                return self.v6_exclusive(bus, instr, was_t, privileged);
                            }
                            // SWP / SWPB
                            let size = match (instr >> 20) & 0x0F {
                                0 => 4,
                                4 => 1,
                                _ => return self.undefined(instr, was_t),
                            };
                            let ea = self.regs[rn];
                            let old = match self.load(bus, ea, size, privileged) {
                                Ok(v) => v,
                                Err(f) => {
                                    self.mem_err(ea, false, f);
                                    return Event::None;
                                }
                            };
                            let nv = self.regs[rm];
                            if let Err(f) = self.store(bus, ea, size, nv, privileged) {
                                self.mem_err(ea, false, f);
                                return Event::None;
                            }
                            self.regs[rd] = old;
                            return Event::None;
                        }
                        // multiplies
                        match (instr >> 20) & 0x0F {
                            0..=3 => {
                                let acc = if (instr >> 20) & 0x0E == 2 {
                                    self.regs[rd]
                                } else {
                                    if instr & 0xF000 != 0 {
                                        return self.undefined(instr, was_t);
                                    }
                                    0
                                };
                                let res = acc.wrapping_add(self.regs[rs].wrapping_mul(self.regs[rm]));
                                self.regs[rn] = res;
                                if instr & 0x0010_0000 != 0 {
                                    self.z = res == 0;
                                    self.n = res >> 31 != 0;
                                }
                                return Event::None;
                            }
                            4 if self.arch == Arch::V6 => return self.v6_umaal(instr),
                            8..=15 => {
                                let acc = if (instr >> 20) & 0x02 != 0 {
                                    ((self.regs[rn] as u64) << 32) | self.regs[rd] as u64
                                } else {
                                    0
                                };
                                let (a, b) = (self.regs[rs], self.regs[rm]);
                                let prod = if instr & 0x0040_0000 != 0 {
                                    ((a as i32 as i64) * (b as i32 as i64)) as u64
                                } else {
                                    a as u64 * b as u64
                                };
                                let res = acc.wrapping_add(prod);
                                self.regs[rd] = res as u32;
                                self.regs[rn] = (res >> 32) as u32;
                                if instr & 0x0010_0000 != 0 {
                                    self.z = res == 0;
                                    self.n = res >> 63 != 0;
                                }
                                return Event::None;
                            }
                            _ => return self.undefined(instr, was_t),
                        }
                    }
                    return self.mode3(bus, instr, was_t, privileged, special_pc);
                } else if instr & 0x0190_0000 == 0x0100_0000 {
                    return self.misc(instr, was_t, privileged, special_pc);
                }
                self.data_processing(instr, was_t, privileged, special_pc)
            }
            2 | 3 => self.data_processing(instr, was_t, privileged, special_pc),
            4..=7 => {
                if (instr >> 24) & 0x0E == 6 && instr & 0x10 != 0 {
                    if self.arch == Arch::V6 {
                        return self.v6_media(instr, was_t);
                    }
                    return self.undefined(instr, was_t);
                }
                // addressing mode 2
                let mut val = if instr & 0x0200_0000 == 0 {
                    instr & 0xFFF
                } else {
                    let mut v = self.regs[rm];
                    let sh = (instr >> 7) & 0x1F;
                    match (instr >> 5) & 3 {
                        0 => v <<= sh,
                        1 => v = if sh != 0 { v >> sh } else { 0 },
                        2 => v = if sh != 0 { ((v as i32) >> sh) as u32 } else if v & 0x8000_0000 != 0 { 0xFFFF_FFFF } else { 0 },
                        _ => {
                            v = if sh != 0 { v.rotate_right(sh) } else { (v >> 1) | if self.c { 0x8000_0000 } else { 0 } };
                        }
                    }
                    v
                };
                if instr & 0x0080_0000 == 0 {
                    val = val.wrapping_neg();
                }
                let (before, after) = if instr & 0x0100_0000 == 0 {
                    if instr & 0x0020_0000 != 0 {
                        privileged = false; // LDRT/STRT
                    }
                    (0, val)
                } else if instr & 0x0020_0000 != 0 {
                    (val, val)
                } else {
                    (val, 0)
                };
                let word = instr & 0x0040_0000 == 0;
                let ea = self.get_reg(rn, was_t, special_pc).wrapping_add(before);
                let size = if word { 4 } else { 1 };
                if instr & 0x0010_0000 != 0 {
                    let r = if word { self.load_rotated(bus, ea, privileged) } else { self.load(bus, ea, size, privileged) };
                    match r {
                        Ok(v) => {
                            if word {
                                self.set_reg(rd, v);
                            } else {
                                self.regs[rd] = v;
                            }
                        }
                        Err(f) => {
                            self.mem_err(ea, false, f);
                            return Event::None;
                        }
                    }
                } else {
                    let v = self.get_reg(rd, was_t, special_pc);
                    if let Err(f) = self.store(bus, ea, size, v, privileged) {
                        self.mem_err(ea, false, f);
                        return Event::None;
                    }
                }
                if after != 0 {
                    self.regs[rn] = ea.wrapping_sub(before).wrapping_add(after);
                }
                Event::None
            }
            8 | 9 => self.block_transfer(bus, instr, was_t, privileged, special_pc),
            10 | 11 => self.branch(instr, was_t, false),
            12 | 13 => self.coproc_mem(bus, instr, was_t, privileged),
            14 => self.coproc_dp(bus, instr, was_t, privileged, false),
            _ => {
                // SWI, with uARM's semihosting for test programs
                let imm = instr & 0x00FF_FFFF;
                if self.hle {
                    return Event::Swi(imm);
                }
                if (was_t && imm == 0xab) || (!was_t && imm == 0x12_3456) {
                    self.semihost(bus);
                    return Event::None;
                }
                let lr = self.cur_pc.wrapping_add(if was_t { 2 } else { 4 });
                self.exception(VEC_SWI, lr, MODE_SVC, false);
                Event::None
            }
        }
    }

    fn semihost<B: Bus>(&mut self, bus: &mut B) {
        use std::io::Write;
        let mut out = Vec::new();
        match self.regs[0] {
            4 => {
                let mut a = self.regs[1];
                while let Ok(ch) = self.load(bus, a, 1, true) {
                    if ch == 0 {
                        break;
                    }
                    out.push(ch as u8);
                    a = a.wrapping_add(1);
                }
            }
            3 => {
                if let Ok(ch) = self.load(bus, self.regs[1], 1, true) {
                    if ch != 0 {
                        out.push(ch as u8);
                    }
                }
            }
            _ => {}
        }
        let _ = std::io::stderr().write_all(&out);
    }

    fn branch(&mut self, instr: u32, was_t: bool, blx: bool) -> Event {
        let mut ea = (((instr << 8) as i32) >> 7) as u32;
        ea = ea.wrapping_add(4);
        if !was_t {
            ea <<= 1;
        }
        ea = ea.wrapping_add(self.cur_pc);
        let ret = self.cur_pc.wrapping_add(if was_t { 2 } else { 4 });
        if blx {
            if instr & 0x0100_0000 != 0 {
                ea = ea.wrapping_add(2);
            }
            self.regs[LR] = ret;
            if !self.t {
                ea |= 1;
            }
        } else {
            if instr & 0x0100_0000 != 0 {
                self.regs[LR] = ret;
            }
            if self.t {
                ea |= 1;
            }
        }
        self.set_pc(ea);
        Event::None
    }

    fn misc(&mut self, instr: u32, was_t: bool, privileged: bool, special_pc: bool) -> Event {
        let rd = ((instr >> 12) & 0x0F) as usize;
        let rn = ((instr >> 16) & 0x0F) as usize;
        let rm = (instr & 0x0F) as usize;
        let rs = ((instr >> 8) & 0x0F) as usize;
        match (instr >> 4) & 0x0F {
            0 => {
                if instr & 0x00BF_0FFF == 0x000F_0000 {
                    self.regs[rd] = if instr & 0x0040_0000 != 0 { self.spsr } else { self.cpsr() };
                } else if instr & 0x00B0_FFF0 == 0x0020_F000 {
                    let v = self.get_reg(rm, was_t, special_pc);
                    self.set_psr((instr >> 16) & 0x0F, privileged, instr & 0x0040_0000 != 0, v);
                } else {
                    return self.undefined(instr, was_t);
                }
                Event::None
            }
            1 | 3 => {
                if instr & 0x0040_0000 != 0 {
                    self.regs[rd] = self.regs[rm].leading_zeros();
                } else {
                    if instr & 0x0FFF_FF00 != 0x012F_FF00 {
                        return self.undefined(instr, was_t);
                    }
                    let target = self.get_reg(rm, was_t, special_pc);
                    if instr & 0x30 == 0x30 {
                        self.regs[LR] = self.cur_pc.wrapping_add(if was_t { 3 } else { 4 });
                    }
                    self.set_pc(target);
                }
                Event::None
            }
            5 => {
                if instr & 0xF00 != 0 {
                    return self.undefined(instr, was_t);
                }
                if crate::compat() {
                    // uARM: overflow judged as an addition for all four, saturated by Rm's sign
                    let (op1, op2) = (self.regs[rm], self.regs[rn]);
                    let sat = |v: u32| if (v as i32) < 0 { 0x8000_0000u32 } else { 0x7fff_ffff };
                    let addov = |a: u32, b: u32| (a as i32).overflowing_add(b as i32).1;
                    let res = match (instr >> 21) & 3 {
                        0 => if addov(op1, op2) { self.q = true; sat(op1) } else { op1.wrapping_add(op2) },
                        1 => if addov(op1, op2) { self.q = true; sat(op1) } else { op1.wrapping_sub(op2) },
                        k => {
                            let d = if addov(op2, op2) { self.q = true; sat(op2) } else { op2.wrapping_add(op2) };
                            let r = if k == 2 { op1.wrapping_add(d) } else { op1.wrapping_sub(d) };
                            if addov(op1, d) { self.q = true; sat(op1) } else { r }
                        }
                    };
                    self.regs[rd] = res;
                    return Event::None;
                }
                let a = self.regs[rm] as i32 as i64;
                let b = self.regs[rn] as i32 as i64;
                let mut q = self.q;
                let res = match (instr >> 21) & 3 {
                    0 => Self::saturate(a + b, &mut q),
                    1 => Self::saturate(a - b, &mut q),
                    2 => {
                        let d = Self::saturate(2 * b, &mut q) as i32 as i64;
                        Self::saturate(a + d, &mut q)
                    }
                    _ => {
                        let d = Self::saturate(2 * b, &mut q) as i32 as i64;
                        Self::saturate(a - d, &mut q)
                    }
                };
                self.q = q;
                self.regs[rd] = res;
                Event::None
            }
            7 => {
                // BKPT
                if self.hle {
                    return self.undefined(instr, was_t);
                }
                self.exception(VEC_PABT, self.cur_pc.wrapping_add(4), MODE_ABT, false);
                Event::None
            }
            8..=15 => {
                if instr & 0x90 != 0x80 {
                    return self.undefined(instr, was_t);
                }
                let mut op1 = self.regs[rm];
                let mut op2 = self.regs[rs];
                let half = |v: u32, top: bool| -> i32 { (if top { v >> 16 } else { v }) as u16 as i16 as i32 };
                let x = instr & 0x20 != 0;
                let y = instr & 0x40 != 0;
                match (instr >> 21) & 3 {
                    0 => {
                        // SMLAxy
                        let p = half(op1, x).wrapping_mul(half(op2, y));
                        let acc = self.regs[rd] as i32;
                        let (res, ov) = p.overflowing_add(acc);
                        if ov {
                            self.q = true;
                        }
                        self.regs[rn] = res as u32;
                    }
                    1 => {
                        // SMLAWy / SMULWy
                        op2 = half(op2, y) as u32;
                        let res = (((op1 as i32 as i64) * (op2 as i32 as i64)) >> 16) as i32;
                        if x {
                            if instr & 0xF000 != 0 {
                                return self.undefined(instr, was_t);
                            }
                            self.regs[rn] = res as u32;
                        } else {
                            let (r, ov) = res.overflowing_add(self.regs[rd] as i32);
                            if ov {
                                self.q = true;
                            }
                            self.regs[rn] = r as u32;
                        }
                    }
                    2 => {
                        // SMLALxy
                        let p = (half(op1, x) as i64) * (half(op2, y) as i64);
                        let acc = ((self.regs[rn] as u64) << 32) | self.regs[rd] as u64;
                        let res = acc.wrapping_add(p as u64);
                        self.regs[rd] = res as u32;
                        self.regs[rn] = (res >> 32) as u32;
                    }
                    _ => {
                        // SMULxy
                        if instr & 0xF000 != 0 {
                            return self.undefined(instr, was_t);
                        }
                        op1 = half(op1, x).wrapping_mul(half(op2, y)) as u32;
                        self.regs[rn] = op1;
                    }
                }
                Event::None
            }
            _ => self.undefined(instr, was_t),
        }
    }

    fn data_processing(&mut self, instr: u32, was_t: bool, privileged: bool, special_pc: bool) -> Event {
        let set_flags = instr & 0x0010_0000 != 0;
        let (op2, mut c_out) = self.shifter(instr, was_t, special_pc);
        let rn = ((instr >> 16) & 0x0F) as usize;
        let rd = ((instr >> 12) & 0x0F) as usize;
        let op = (instr >> 21) & 0x0F;
        let op1 = if op == 13 || op == 15 { 0 } else { self.get_reg(rn, was_t, special_pc) };
        let mut v = self.v;
        let res;
        let test_only;
        match op {
            0 => {
                res = op1 & op2;
                test_only = false;
            }
            1 => {
                res = op1 ^ op2;
                test_only = false;
            }
            2 | 10 => {
                res = op1.wrapping_sub(op2);
                if set_flags {
                    v = (op1 as i32).overflowing_sub(op2 as i32).1;
                    c_out = op1 >= op2;
                }
                test_only = op == 10;
            }
            3 => {
                res = op2.wrapping_sub(op1);
                if set_flags {
                    v = (op2 as i32).overflowing_sub(op1 as i32).1;
                    c_out = op2 >= op1;
                }
                test_only = false;
            }
            4 | 11 => {
                res = op1.wrapping_add(op2);
                if set_flags {
                    v = (op1 as i32).overflowing_add(op2 as i32).1;
                    c_out = res < op1;
                }
                test_only = op == 11;
            }
            5 => {
                let r64 = op1 as u64 + op2 as u64 + self.c as u64;
                res = r64 as u32;
                if set_flags {
                    c_out = r64 >> 32 != 0;
                    v = if crate::compat() { (r64 >> 31) == 1 || (r64 >> 31) == 2 } else { ((op1 ^ op2 ^ 0x8000_0000) & (op1 ^ res)) >> 31 != 0 };
                }
                test_only = false;
            }
            6 => {
                let r64 = (op1 as u64).wrapping_sub(op2 as u64).wrapping_sub((!self.c) as u64);
                res = r64 as u32;
                if set_flags {
                    c_out = r64 >> 32 == 0;
                    v = ((op1 ^ op2) & (op1 ^ res)) >> 31 != 0;
                }
                test_only = false;
            }
            7 => {
                let r64 = (op2 as u64).wrapping_sub(op1 as u64).wrapping_sub((!self.c) as u64);
                res = r64 as u32;
                if set_flags {
                    c_out = r64 >> 32 == 0;
                    v = ((op2 ^ op1) & (op2 ^ res)) >> 31 != 0;
                }
                test_only = false;
            }
            8 => {
                if !set_flags {
                    return self.undefined(instr, was_t);
                }
                res = op1 & op2;
                test_only = true;
            }
            9 => {
                if !set_flags {
                    // MSR CPSR, #imm
                    let val = (instr & 0xFF).rotate_right(((instr >> 8) & 0x0F) * 2);
                    self.set_psr((instr >> 16) & 0x0F, privileged, false, val);
                    return Event::None;
                }
                res = op1 ^ op2;
                test_only = true;
            }
            12 => {
                res = op1 | op2;
                test_only = false;
            }
            13 => {
                res = op2;
                test_only = false;
            }
            14 => {
                res = op1 & !op2;
                test_only = false;
            }
            _ => {
                res = !op2;
                test_only = false;
            }
        }
        if (op == 10 || op == 11) && !set_flags {
            if op == 11 {
                // MSR SPSR, #imm
                let val = (instr & 0xFF).rotate_right(((instr >> 8) & 0x0F) * 2);
                self.set_psr((instr >> 16) & 0x0F, privileged, true, val);
                return Event::None;
            }
            return self.undefined(instr, was_t);
        }

        if !set_flags {
            self.set_reg(rd, res);
        } else if !test_only && rd == PC {
            // xxxS PC: return from exception
            let sr = self.spsr;
            self.set_psr_lo8(sr);
            self.set_psr_hi8(sr);
            self.regs[PC] = res;
        } else {
            if !test_only {
                self.set_reg(rd, res);
            }
            self.c = c_out;
            self.n = res >> 31 != 0;
            self.z = res == 0;
            if matches!(op, 2..=7 | 10 | 11) {
                self.v = v;
            }
        }
        Event::None
    }

    fn mode3<B: Bus>(&mut self, bus: &mut B, instr: u32, was_t: bool, privileged: bool, special_pc: bool) -> Event {
        let rn = ((instr >> 16) & 0x0F) as usize;
        let rd = ((instr >> 12) & 0x0F) as usize;
        let mut inv = false;
        let mut val = if instr & 0x0040_0000 != 0 {
            ((instr >> 4) & 0xF0) | (instr & 0x0F)
        } else {
            if instr & 0xF00 != 0 {
                inv = true;
            }
            self.regs[(instr & 0x0F) as usize]
        };
        let mut l = instr & 0x0010_0000 != 0;
        let h = instr & 0x20 != 0;
        let s = instr & 0x40 != 0;
        #[derive(PartialEq)]
        enum K {
            H,
            Sh,
            Sb,
            D,
        }
        let mut kind = if s && h {
            K::Sh
        } else if s {
            K::Sb
        } else if h {
            K::H
        } else {
            inv = true;
            K::H
        };
        if s && !l {
            kind = K::D;
            l = !h;
        }
        if instr & 0x0080_0000 == 0 {
            val = val.wrapping_neg();
        }
        let (before, after) = if instr & 0x0100_0000 == 0 {
            if instr & 0x0020_0000 != 0 {
                inv = true;
            }
            (0, val)
        } else if instr & 0x0020_0000 != 0 {
            (val, val)
        } else {
            (val, 0)
        };
        if inv {
            return self.undefined(instr, was_t);
        }
        let ea = self.get_reg(rn, was_t, special_pc).wrapping_add(before);
        if l {
            match kind {
                K::H | K::Sh | K::Sb => {
                    let size = if kind == K::Sb { 1 } else { 2 };
                    match self.load(bus, ea, size, privileged) {
                        Ok(v) => {
                            self.regs[rd] = match kind {
                                K::Sh => v as u16 as i16 as i32 as u32,
                                K::Sb => v as u8 as i8 as i32 as u32,
                                _ => v,
                            }
                        }
                        Err(f) => {
                            self.mem_err(ea, false, f);
                            return Event::None;
                        }
                    }
                }
                K::D => {
                    let pa = match self.translate(bus, ea, 8, false, privileged) {
                        Ok(p) => p,
                        Err(f) => {
                            self.mem_err(ea, false, f);
                            return Event::None;
                        }
                    };
                    match (bus.read(pa, 4), bus.read(pa + 4, 4)) {
                        (Some(a), Some(b)) => {
                            self.regs[rd] = a;
                            self.regs[(rd + 1) & 15] = b;
                        }
                        _ => {
                            self.mem_err(ea, false, 10);
                            return Event::None;
                        }
                    }
                }
            }
        } else {
            match kind {
                K::H => {
                    let v = self.get_reg(rd, was_t, special_pc);
                    if let Err(f) = self.store(bus, ea, 2, v, privileged) {
                        self.mem_err(ea, false, f);
                        return Event::None;
                    }
                }
                K::Sh | K::Sb => return self.undefined(instr, was_t),
                K::D => {
                    let pa = match self.translate(bus, ea, 8, true, privileged) {
                        Ok(p) => p,
                        Err(f) => {
                            self.mem_err(ea, false, f);
                            return Event::None;
                        }
                    };
                    let (a, b) = (self.regs[rd], self.regs[(rd + 1) & 15]);
                    if !bus.write(pa, 4, a) || !bus.write(pa + 4, 4, b) {
                        self.mem_err(ea, false, 10);
                        return Event::None;
                    }
                }
            }
        }
        if after != 0 {
            self.regs[rn] = ea.wrapping_sub(before).wrapping_add(after);
        }
        Event::None
    }

    fn block_transfer<B: Bus>(&mut self, bus: &mut B, instr: u32, was_t: bool, privileged: bool, special_pc: bool) -> Event {
        let is_load = instr & 0x0010_0000 != 0;
        let base = ((instr >> 16) & 0x0F) as usize;
        let list = instr & 0xFFFF;
        let uses_usr = self.mode == MODE_USR || self.mode == MODE_SYS;
        let s = instr & 0x0040_0000 != 0 && !uses_usr;
        let wbk = instr & 0x0020_0000 != 0;
        let inc = instr & 0x0080_0000 != 0;
        let bfr = instr & 0x0100_0000 != 0;
        let (mut user_regs, mut copy_spsr) = (false, false);
        if s {
            if is_load && list & (1 << PC) != 0 {
                copy_spsr = true;
            } else {
                user_regs = true;
            }
        }
        let orig_base = self.regs[base];
        let mut ea = orig_base;
        let mut loaded_pc = 0xFFFF_FFFFu32;
        for idx in 0..16 {
            let r = if inc { idx } else { 15 - idx };
            if list & (1 << r) == 0 {
                continue;
            }
            let mut val = 0;
            if !is_load {
                val = self.get_reg(r, was_t, special_pc);
                if user_regs {
                    if (8..=12).contains(&r) && self.mode == MODE_FIQ {
                        val = self.extra[r - 8];
                    } else if r == SP {
                        val = self.bank_usr.r13;
                    } else if r == LR {
                        val = self.bank_usr.r14;
                    }
                }
            }
            if bfr {
                ea = if inc { ea.wrapping_add(4) } else { ea.wrapping_sub(4) };
            }
            let a = if self.control & 2 == 0 { ea & !3 } else { ea };
            let res = if is_load { self.load(bus, a, 4, privileged) } else { self.store(bus, a, 4, val, privileged).map(|_| 0) };
            match res {
                Err(f) => {
                    self.mem_err(ea, false, f);
                    if list & (1 << base) != 0 {
                        self.set_reg(base, orig_base);
                    }
                    return Event::None;
                }
                Ok(v) => val = v,
            }
            if !bfr {
                ea = if inc { ea.wrapping_add(4) } else { ea.wrapping_sub(4) };
            }
            if is_load {
                if user_regs {
                    if (8..=12).contains(&r) && self.mode == MODE_FIQ {
                        self.extra[r - 8] = val;
                        continue;
                    } else if r == SP {
                        self.bank_usr.r13 = val;
                        continue;
                    } else if r == LR {
                        self.bank_usr.r14 = val;
                        continue;
                    }
                }
                if r == PC && copy_spsr {
                    loaded_pc = val;
                } else {
                    self.set_reg(r, val);
                }
            }
        }
        if wbk {
            self.regs[base] = ea;
        }
        if copy_spsr {
            let sr = self.spsr;
            self.set_psr_lo8(sr);
            self.set_psr_hi8(sr);
            self.regs[PC] = loaded_pc & if self.t { !1 } else { !3 };
        }
        Event::None
    }

    fn cp_allowed(&self, cp: u8, privileged: bool) -> bool {
        if cp >= 14 {
            privileged
        } else {
            self.cpar & (1 << cp) != 0
        }
    }

    fn coproc_mem<B: Bus>(&mut self, _bus: &mut B, instr: u32, was_t: bool, privileged: bool) -> Event {
        if self.arch == Arch::V6 && matches!((instr >> 8) & 0x0F, 10 | 11) {
            return self.vfp_mem(_bus, instr, was_t);
        }
        // LDC/STC/MCRR/MRRC: only WMMX (cp0/cp1) uses them
        let cp = ((instr >> 8) & 0x0F) as u8;
        if cp <= 1 && self.wmmx.is_some() && self.arch != Arch::V6 && self.cp_allowed(cp, privileged) {
            return self.wmmx_mem(_bus, instr, was_t, privileged);
        }
        self.undefined(instr, was_t)
    }

    fn coproc_dp<B: Bus>(&mut self, bus: &mut B, instr: u32, was_t: bool, privileged: bool, two: bool) -> Event {
        let cp = ((instr >> 8) & 0x0F) as u8;
        if self.arch == Arch::V6 {
            if (cp == 10 || cp == 11) && !two {
                return self.vfp_dp(instr, was_t);
            }
            if cp == 15 && self.hle {
                let ok = instr & 0x10 != 0
                    && !two
                    && self.v6_cp15_user(
                        instr & 0x0010_0000 != 0,
                        (instr >> 21) & 7,
                        ((instr >> 12) & 0x0F) as usize,
                        (instr >> 16) & 0x0F,
                        instr & 0x0F,
                        (instr >> 5) & 7,
                    );
                return if ok { Event::None } else { self.undefined(instr, was_t) };
            }
        }
        if !self.cp_allowed(cp, privileged) {
            return self.undefined(instr, was_t);
        }
        if cp <= 1 && self.wmmx.is_some() && self.arch != Arch::V6 {
            return self.wmmx_dp(instr, was_t, two);
        }
        if instr & 0x10 == 0 {
            // CDP: nothing ported implements one
            return self.undefined(instr, was_t);
        }
        let read = instr & 0x0010_0000 != 0;
        let op1 = ((instr >> 21) & 7) as u8;
        let rx = ((instr >> 12) & 0x0F) as usize;
        let crn = ((instr >> 16) & 0x0F) as u8;
        let crm = (instr & 0x0F) as u8;
        let op2 = ((instr >> 5) & 7) as u8;
        let ok = if cp == 15 {
            self.cp15(bus, two, read, op1, rx, crn, crm, op2)
        } else if read {
            match bus.mrc(cp, two, op1, crn, crm, op2) {
                Some(v) => {
                    self.set_reg(rx, v);
                    true
                }
                None => false,
            }
        } else {
            let v = self.get_reg_external(rx);
            bus.mcr(cp, two, op1, crn, crm, op2, v)
        };
        if ok {
            Event::None
        } else {
            self.undefined(instr, was_t)
        }
    }

    /// A register as a coprocessor or debugger sees it (PC = the current instruction).
    pub fn get_reg_external(&self, r: usize) -> u32 {
        if r == PC {
            self.cur_pc + self.t as u32
        } else {
            self.regs[r]
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cp15<B: Bus>(&mut self, _bus: &mut B, two: bool, read: bool, op1: u8, rx: usize, crn: u8, crm: u8, op2: u8) -> bool {
        let mut val = if read { 0 } else { self.get_reg_external(rx) };
        if op1 != 0 || two {
            return false;
        }
        let ok = match crn {
            0 => {
                if !read || crm != 0 {
                    false
                } else if op2 == 0 {
                    val = self.cpuid;
                    true
                } else if op2 == 1 {
                    val = self.cache_id;
                    true
                } else {
                    false
                }
            }
            1 => {
                if op2 == 0 && crm == 0 {
                    if read {
                        val = self.control;
                    } else {
                        val |= 0x0070;
                        val &= !0x0080;
                        let changed = val ^ self.control;
                        self.mem_gen = self.mem_gen.wrapping_add(1);
                        if changed & 0x84F0 != 0 {
                            eprintln!("cp15: unsupported control bits changed (0x{:08x}): 0x{:08x} -> 0x{:08x}", changed & 0x84F0, self.control, val);
                        }
                        if changed & 0x2000 != 0 {
                            self.vector_base = if val & 0x2000 != 0 { 0xFFFF_0000 } else { 0 };
                            self.control ^= 0x2000;
                        }
                        if changed & 0x200 != 0 {
                            self.mmu.r = val & 0x200 != 0;
                            self.control ^= 0x200;
                        }
                        if changed & 0x100 != 0 {
                            self.mmu.s = val & 0x100 != 0;
                            self.control ^= 0x100;
                        }
                        if changed & 1 != 0 {
                            // the switch takes effect late: uARM's 2 instructions, or on an
                            // XScale (not in compat mode) the fetch after the 3-instruction
                            // CPWAIT, which code that turns the MMU on from a physical address
                            // relies on (the Centro DAL's resume: mcr c1; mcr; mcr; mov pc)
                            self.mmu_switch_cy = if self.arch != Arch::V6 && !crate::compat() { 4 } else { 2 };
                            self.control ^= 1;
                        }
                        // the cache and write-buffer enables are kept as written
                        if !crate::compat() {
                            self.control = (self.control & !0x1806) | (val & 0x1806);
                        }
                    }
                    true
                } else if crm == 1 {
                    if read {
                        val = 0;
                    }
                    true
                } else if op2 == 1 {
                    if read {
                        val = self.acp;
                    } else {
                        self.acp = val;
                    }
                    true
                } else {
                    false
                }
            }
            2 => {
                if read {
                    val = self.ttb;
                } else {
                    if self.control & 1 != 0 {
                        self.mmu.set_ttb(Some(val));
                    }
                    self.ttb = val;
                    self.code_gen = self.code_gen.wrapping_add(1);
                self.mem_gen = self.mem_gen.wrapping_add(1);
                self.gen_causes[2] += 1;
                }
                true
            }
            3 => {
                if read {
                    val = self.mmu.domains;
                } else {
                    self.mmu.domains = val;
                    self.mem_gen = self.mem_gen.wrapping_add(1);
                }
                true
            }
            5 => {
                if read {
                    val = self.fsr;
                } else {
                    self.fsr = val;
                }
                true
            }
            6 => {
                if read {
                    val = self.far;
                } else {
                    self.far = val;
                }
                true
            }
            7 => match (crm, op2) {
                (5, 0) | (7, 0) | (5, 2) | (7, 2) => {
                    self.icache.inval();
                    self.code_gen = self.code_gen.wrapping_add(1);
                self.mem_gen = self.mem_gen.wrapping_add(1);
                self.gen_causes[3] += 1;
                    true
                }
                (5, 1) | (7, 1) => {
                    self.icache.inval_addr(val);
                    self.blocks_inval_line(val);
                    true
                }
                (10, 4) | (10, 1) | (6, 0) | (6, 1) | (6, 2) | (2, 5) | (5, 6) | (0, 4) | (14, 2) | (10, 0) | (10, 2) => true,
                _ => false,
            },
            8 => {
                self.mmu.flush();
                self.code_gen = self.code_gen.wrapping_add(1);
                self.mem_gen = self.mem_gen.wrapping_add(1);
                self.gen_causes[4] += 1;
                true
            }
            9 => (crm == 1 || crm == 2) && op2 == 0,
            10 => !read && crm == 0 && (op2 == 0 || op2 == 1),
            13 => {
                if read {
                    val = self.pid;
                } else {
                    self.pid = val & 0xfe00_0000;
                    self.mem_gen = self.mem_gen.wrapping_add(1);
                }
                true
            }
            14 => {
                if op2 == 0 && matches!(crm, 8 | 9 | 0 | 3 | 4) {
                    val = 0;
                    true
                } else {
                    false
                }
            }
            15 => {
                if op2 == 0 && crm == 1 {
                    if read {
                        val = self.cpar as u32;
                    } else {
                        self.cpar = (val & 0x3FFF) as u16;
                    }
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if ok && read {
            self.set_reg(rx, val);
        }
        ok
    }

    fn step_thumb<B: Bus>(&mut self, bus: &mut B) -> Event {
        let privileged = self.mode != MODE_USR;
        let pc = self.regs[PC];
        self.cur_pc = pc;
        let fetch = if pc < 0x0200_0000 { pc | self.pid } else { pc };
        let got = if self.hle { bus.read(pc, 2).ok_or(10) } else { self.icache.fetch(&mut self.mmu, bus, fetch, 2, privileged) };
        let it = match got {
            Ok(v) => v,
            Err(fsr) => {
                self.mem_err(pc, true, fsr);
                return Event::None;
            }
        };
        self.regs[PC] = pc.wrapping_add(2);
        self.exec_thumb(bus, it, privileged)
    }

    /// A Thumb halfword `it` at cur_pc, with the PC already past it (step_thumb and the block
    /// cache): decoded into its ARM form and run by exec, or (BL, BLX) here.
    pub(super) fn exec_thumb<B: Bus>(&mut self, bus: &mut B, it: u32, privileged: bool) -> Event {
        let mut instr: u32 = 0xE000_0000;
        let mut special_pc = false;

        macro_rules! undefined {
            () => {{
                let i = 0xE7F0_00F0 | (it & 0x0F) | ((it & 0xFFF0) << 4);
                return self.exec(bus, i, true, privileged, false);
            }};
        }

        match it >> 12 {
            0 | 1 => {
                if it & 0x1800 != 0x1800 {
                    instr |= 0x01B0_0000 | ((it & 7) << 12) | ((it >> 3) & 7) | ((it >> 6) & 0x60) | ((it << 1) & 0xF80);
                } else {
                    let sub = it & 0x0200 != 0;
                    instr |= ((if sub { 5 } else { 9 }) << 20) | ((it & 0x38) << 13) | ((it & 0x07) << 12) | ((it >> 6) & 0x07);
                    if it & 0x0400 != 0 {
                        instr |= 0x0200_0000;
                    }
                }
            }
            2 | 3 => {
                instr |= it & 0xFF;
                match (it >> 11) & 3 {
                    0 => instr |= 0x03B0_0000 | ((it & 0x0700) << 4),
                    1 => instr |= 0x0350_0000 | ((it & 0x0700) << 8),
                    2 => instr |= 0x0290_0000 | ((it & 0x0700) << 4) | ((it & 0x0700) << 8),
                    _ => instr |= 0x0250_0000 | ((it & 0x0700) << 4) | ((it & 0x0700) << 8),
                }
            }
            4 => {
                if it & 0x0800 != 0 {
                    // LDR(3), PC-relative
                    instr |= 0x059F_0000 | ((it & 0xFF) << 2) | ((it & 0x700) << 4);
                    special_pc = true;
                } else if it & 0x0400 != 0 {
                    let vd = ((it & 7) | ((it >> 4) & 0x08)) as usize;
                    let vm = ((it >> 3) & 0xF) as usize;
                    match (it >> 8) & 3 {
                        0 => {
                            let mut t = self.get_reg(vd, true, false).wrapping_add(self.get_reg(vm, true, false));
                            if vd == PC {
                                t |= 1;
                            }
                            self.set_reg(vd, t);
                            return Event::None;
                        }
                        1 => instr |= 0x0150_0000 | ((vd as u32) << 16) | vm as u32,
                        2 => {
                            let mut t = self.get_reg(vm, true, false);
                            if vd == PC {
                                t |= 1;
                            }
                            self.set_reg(vd, t);
                            return Event::None;
                        }
                        _ => {
                            // BX / BLX
                            if it == 0x4778 {
                                // BX PC
                                let t = self.regs[PC].wrapping_add(2) & !3;
                                self.set_pc(t);
                                return Event::None;
                            }
                            let target = self.get_reg(vm, true, false);
                            if it & 0x80 != 0 {
                                self.regs[LR] = self.regs[PC] | 1;
                            }
                            self.set_pc(target);
                            return Event::None;
                        }
                    }
                } else {
                    const VAL_TABL: [u32; 16] = [
                        0x0010_0000, 0x0030_0000, 0x01B0_0010, 0x01B0_0030, 0x01B0_0050, 0x00B0_0000, 0x00D0_0000, 0x01B0_0070,
                        0x0110_0000, 0x0270_0000, 0x0150_0000, 0x0170_0000, 0x0190_0000, 0x0010_0090, 0x01D0_0000, 0x01F0_0000,
                    ];
                    const USE16: u32 = 0x2AAE_280A;
                    const USE12: u32 = 0xA208_AAAA;
                    const USE8: u32 = 0x0800_C3F0;
                    const USE0: u32 = 0xFFF3_BEAF;
                    let vals = [0u32, 0, it & 7, (it >> 3) & 7];
                    let op = (it >> 6) & 15;
                    instr |= VAL_TABL[op as usize];
                    let s = op << 1;
                    instr |= vals[((USE16 >> s) & 3) as usize] << 16;
                    instr |= vals[((USE12 >> s) & 3) as usize] << 12;
                    instr |= vals[((USE8 >> s) & 3) as usize] << 8;
                    instr |= vals[((USE0 >> s) & 3) as usize];
                }
            }
            5 => {
                const VAL_TABL: [u32; 8] = [0x0780_0000, 0x0180_00B0, 0x07C0_0000, 0x0190_00D0, 0x0790_0000, 0x0190_00B0, 0x07D0_0000, 0x0190_00F0];
                instr |= ((it >> 6) & 7) | ((it & 7) << 12) | ((it & 0x38) << 13) | VAL_TABL[((it >> 9) & 7) as usize];
            }
            6 => {
                instr |= ((it & 7) << 12) | ((it & 0x38) << 13) | ((it >> 4) & 0x7C) | 0x0580_0000;
                if it & 0x0800 != 0 {
                    instr |= 0x0010_0000;
                }
            }
            7 => {
                instr |= ((it & 7) << 12) | ((it & 0x38) << 13) | ((it >> 6) & 0x1F) | 0x05C0_0000;
                if it & 0x0800 != 0 {
                    instr |= 0x0010_0000;
                }
            }
            8 => {
                instr |= ((it & 7) << 12) | ((it & 0x38) << 13) | ((it >> 5) & 0x0E) | ((it >> 1) & 0x300) | 0x01C0_00B0;
                if it & 0x0800 != 0 {
                    instr |= 0x0010_0000;
                }
            }
            9 => {
                instr |= ((it & 0x700) << 4) | ((it & 0xFF) << 2) | 0x058D_0000;
                if it & 0x0800 != 0 {
                    instr |= 0x0010_0000;
                }
            }
            10 => {
                instr |= ((it & 0x700) << 4) | (it & 0xFF) | 0x028D_0F00;
                if it & 0x0800 == 0 {
                    instr |= 0x0002_0000;
                    special_pc = true;
                }
            }
            11 => {
                if it & 0x0600 == 0x0400 {
                    instr |= (it & 0xFF) | 0x000D_0000;
                    if it & 0x0800 != 0 {
                        if it & 0x0100 != 0 {
                            instr |= 0x8000;
                        }
                        instr |= 0x08B0_0000;
                    } else {
                        if it & 0x0100 != 0 {
                            instr |= 0x4000;
                        }
                        instr |= 0x0920_0000;
                    }
                } else if it & 0x0100 != 0 {
                    undefined!();
                } else {
                    match (it >> 9) & 7 {
                        0 => instr |= 0x020D_DF00 | (it & 0x7F) | if it & 0x80 != 0 { 0x0040_0000 } else { 0x0080_0000 },
                        7 => instr |= 0x0120_0070 | (it & 0x0F) | ((it & 0xF0) << 4),
                        _ => {
                            if self.arch == Arch::V6 {
                                if let Some(ev) = self.v6_thumb(it) {
                                    return ev;
                                }
                            }
                            undefined!()
                        }
                    }
                }
            }
            12 => {
                instr |= 0x0880_0000 | ((it & 0x700) << 8) | (it & 0xFF);
                if it & 0x0800 != 0 {
                    instr |= 0x0010_0000;
                }
                if (1 << ((it >> 8) & 7)) & it == 0 {
                    instr |= 0x0020_0000;
                }
            }
            13 => {
                let c = (it >> 8) & 0x0F;
                if c == 14 {
                    undefined!();
                } else if c == 15 {
                    instr |= 0x0F00_0000 | (it & 0xFF);
                } else {
                    instr = (c << 28) | 0x0A00_0000 | (it & 0xFF);
                    if it & 0x80 != 0 {
                        instr |= 0x00FF_FF00;
                    }
                }
            }
            _ => {
                let v16 = it & 0x7FF;
                match (it >> 11) & 3 {
                    0 => {
                        instr |= 0x0A00_0000 | v16;
                        if it & 0x0400 != 0 {
                            instr |= 0x00FF_F800;
                        }
                    }
                    1 => {
                        // BLX suffix
                        let next = self.regs[PC];
                        self.regs[PC] = self.regs[LR].wrapping_add(2).wrapping_add(v16 << 1) & !3;
                        self.regs[LR] = next | 1;
                        self.t = false;
                        return Event::None;
                    }
                    2 => {
                        // BL/BLX prefix
                        let mut off = v16;
                        if it & 0x0400 != 0 {
                            off |= 0x000F_F800;
                        }
                        self.regs[LR] = self.regs[PC].wrapping_add(off << 12);
                        return Event::None;
                    }
                    _ => {
                        // BL suffix
                        let next = self.regs[PC];
                        self.regs[PC] = self.regs[LR].wrapping_add(2).wrapping_add(v16 << 1);
                        self.regs[LR] = next | 1;
                        return Event::None;
                    }
                }
            }
        }
        self.exec(bus, instr, true, privileged, special_pc)
    }

    /// A cheap snapshot for the flight recorder: pc, cpsr, r0-r14.
    pub fn snapshot(&self) -> [u32; 17] {
        let mut s = [0u32; 17];
        s[0] = self.regs[PC];
        s[1] = self.cpsr() | if self.t { 0 } else { 0 };
        s[2..17].copy_from_slice(&self.regs[0..15]);
        s
    }

    pub fn format_snapshot(s: &[u32; 17]) -> String {
        format!(
            "{:08x} {} {:08x} r0={:08x} r1={:08x} r2={:08x} r3={:08x} r4={:08x} r5={:08x} r6={:08x} r7={:08x} r8={:08x} r9={:08x} r10={:08x} r11={:08x} r12={:08x} sp={:08x} lr={:08x}",
            s[0], if s[1] & 0x20 != 0 { 'T' } else { 'A' }, s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15], s[16]
        )
    }

    /// The CPU state before the next instruction, as a line, for traces.
    pub fn trace_line(&self) -> String {
        let r = &self.regs;
        format!(
            "{:08x} {} {:08x} r0={:08x} r1={:08x} r2={:08x} r3={:08x} r4={:08x} r5={:08x} r6={:08x} r7={:08x} r8={:08x} r9={:08x} r10={:08x} r11={:08x} r12={:08x} sp={:08x} lr={:08x}",
            self.regs[PC],
            if self.t { 'T' } else { 'A' },
            self.cpsr(),
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14]
        )
    }
}
