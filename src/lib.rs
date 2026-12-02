//! An ARM CPU core shared by two emulators: the Palm Treo's XScale (ARMv5TE, full system: MMU,
//! instruction cache, cp15, exceptions; ~/dev/palmCentroEmu) and the Nokia E72's ARM1136
//! (ARMv6 and VFPv2, user mode under a high-level kernel that takes SWIs, faults and undefined
//! instructions as events; ~/dev/nokiaE72Emu). A Rust port of Dmitry Grinberg's uARM CPU
//! (GPL v3), checked against uARM's C original instruction by instruction
//! (palmCentroEmu/tools/cpu-fuzz.py).

pub mod cpu;
#[cfg(target_arch = "aarch64")]
pub mod jit_asm;
pub mod icache;
pub mod mmu;

pub use cpu::{Cpu, Event};

/// uARM-compatible mode: undo every place this core deliberately differs from uARM's C original
/// (F bit on exceptions, MSR to the SPSR, ADCS/QSUB flags, alignment faults, cp15 control bits),
/// so a machine can be run beside uARM and compared instruction for instruction. Off by
/// default; the Palm emulator sets it from PALM_UARM_COMPAT.
pub static UARM_COMPAT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline(always)]
pub fn compat() -> bool {
    UARM_COMPAT.load(std::sync::atomic::Ordering::Relaxed)
}

/// The physical bus as the CPU (and the DMA controller) sees it.
pub trait Bus {
    /// sizes 1, 2 and 4
    fn read(&mut self, pa: u32, size: u32) -> Option<u32>;
    fn write(&mut self, pa: u32, size: u32, val: u32) -> bool;
    /// a 32-byte line of plain memory, for the instruction cache
    fn read_line(&mut self, pa: u32) -> Option<[u32; 8]>;
    fn mrc(&mut self, cp: u8, two: bool, op1: u8, crn: u8, crm: u8, op2: u8) -> Option<u32>;
    #[allow(clippy::too_many_arguments)]
    fn mcr(&mut self, cp: u8, two: bool, op1: u8, crn: u8, crm: u8, op2: u8, val: u32) -> bool;
    fn irq(&self) -> bool;
    fn fiq(&self) -> bool;
    /// A host pointer to the plain memory of the 1 KB physical page at `pa` (1 KB aligned),
    /// and whether writes may go straight to it: memory read and written with no side effects
    /// (RAM; ROM read-only), for the JIT's direct accesses. None (the default): through read
    /// and write.
    fn host_page(&mut self, _pa: u32) -> Option<(*mut u8, bool)> {
        None
    }
}
