//! A block cache for the full-system (XScale) core: runs of ARM instruction words fetched once,
//! kept by their address, privilege and process ID, and run one after another without a fetch,
//! an interrupt check or the caller's per-instruction work between them. Opt-in
//! (`Cpu::enable_blocks`): palm-emu uses it, and the E72's high-level ARM1136 mode (below).
//!
//! - A block is fetched through the instruction cache model, as `step` would, and ends after a
//!   branch, a write to the PC, a coprocessor or status-register instruction, an exception
//!   instruction, at a page's end or after BLOCK_MAX words; a fetch fault ends it before the
//!   faulting word (the fault is taken when that word is reached, by `step`).
//! - A block holds its words as the instruction cache holds a line: code that rewrites itself
//!   sees its old instructions until it invalidates (as with the cache model and the real
//!   part), and, as on a cache hit, a domain change doesn't take a block's words away. A
//!   line's invalidate drops the blocks that could cover it; all of them are dropped when
//!   code_gen moves: the whole cache invalidated, a TLB flush, a new page table, the MMU
//!   switched on or off, the CPU reset. (Palm OS writes the domains and invalidates single
//!   lines thousands of times a second: dropping everything then made most runs rebuild.)
//! - After each instruction the block stops if the PC isn't the next word (a branch taken, an
//!   exception), the mode or the Thumb state changed, code_gen moved, or the MMU switch is
//!   pending; the caller gets the number run.
//! - Interrupts are taken between blocks, as `step` takes them between instructions.
//! - A pending MMU switch, and Thumb on the XScale (as before: palm-emu's runs stay as they
//!   were), run one instruction by `step`.
//! - The high-level mode (the E72): Thumb blocks of halfwords too, fetched through the bus as
//!   `step` fetches; no interrupts; an event (SWI, a fault, an undefined word) ends the block
//!   where `step` returns it, that instruction counted; nothing there moves code_gen, so code
//!   that changed is told with `code_changed`. One cache (and its JIT) can be shared by
//!   CPUs that see the same code: take_blocks, put_blocks.

use super::{Cpu, Event, MODE_FIQ, MODE_IRQ, MODE_USR, PC, VEC_FIQ, VEC_IRQ};
use crate::Bus;

/// the longest block, in instructions
pub const BLOCK_MAX: usize = 16;
/// the most instructions one run_block call runs, chaining blocks
pub const CHAIN_MAX: u32 = 64;
/// entries in the direct-mapped cache by default (a power of two; PALM_BLOCK_ENTRIES)
const ENTRIES: usize = 2048;

#[derive(Clone)]
struct Entry {
    /// the fetch address (with the process ID) | 1 for privileged; u32::MAX when empty
    tag: u64,
    len: u8,
    words: [u32; BLOCK_MAX],
    /// its JIT code (jit.rs), good while `epoch` is the code buffer's, made for `code_pc`
    code: usize,
    link: usize,
    epoch: u32,
    code_pc: u32,
}

pub struct Blocks {
    entries: Vec<Entry>,
    mask: usize,
    gen: u32,
    /// blocks built and blocks run, for a look at the hit rate
    pub built: u64,
    pub run: u64,
    /// times the whole cache was dropped (code_gen moved), and blocks dropped one by one (a
    /// line or a range invalidated)
    pub clears: u64,
    pub dropped: u64,
    /// the JIT for these blocks, when on (jit.rs, aarch64 hosts): its code is the blocks', so
    /// it goes where they go (take_blocks)
    #[cfg(target_arch = "aarch64")]
    pub(super) jit: Option<Box<super::jit::Jit>>,
}

impl Blocks {
    pub fn new() -> Blocks {
        Blocks::with_entries(ENTRIES)
    }

    /// `n` entries by default (a power of two), PALM_BLOCK_ENTRIES if set
    pub fn with_entries(n: usize) -> Blocks {
        let n = std::env::var("PALM_BLOCK_ENTRIES").ok().and_then(|v| v.parse::<usize>().ok()).filter(|n| n.is_power_of_two()).unwrap_or(n);
        Blocks { entries: vec![Entry { tag: u64::MAX, len: 0, words: [0; BLOCK_MAX], code: 0, link: 0, epoch: 0, code_pc: 0 }; n], mask: n - 1, gen: 0, built: 0, run: 0, clears: 0, dropped: 0, #[cfg(target_arch = "aarch64")] jit: None }
    }

    fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.tag = u64::MAX;
        }
    }

    /// Code in [va, va + len) changed (a loader wrote it, an IMB, a chunk freed for reuse): the
    /// blocks over it go. For a cache shared between CPUs (take_blocks), with none holding it;
    /// fetch addresses, so with a process ID in force use Cpu::code_changed.
    pub fn code_changed(&mut self, va: u32, len: u32) {
        self.inval_range(va, va.wrapping_add(len));
        #[cfg(target_arch = "aarch64")]
        if let Some(j) = self.jit.as_mut() {
            j.jc_clear();
        }
    }

    /// Drop the blocks that could hold a word of the 32-byte line at `va` (a fetch address,
    /// with the process ID).
    pub(super) fn inval_line(&mut self, va: u32) {
        let line = va & !31;
        self.inval_range(line, line.wrapping_add(32));
    }

    /// Drop the blocks that could hold code in [lo, hi) (fetch addresses): ARM blocks starting
    /// up to BLOCK_MAX words before it or in it, Thumb blocks up to BLOCK_MAX halfwords, looked
    /// up slot by slot; for a range with more starts than the cache has entries, each entry
    /// once instead.
    pub(super) fn inval_range(&mut self, lo: u32, hi: u32) {
        let (lo64, hi64) = (lo as u64, lo as u64 + hi.wrapping_sub(lo) as u64);
        let first = (lo & !1).wrapping_sub(4 * (BLOCK_MAX as u32 - 1));
        let starts = hi.wrapping_sub(first).div_ceil(2) as usize;
        if starts > self.entries.len() {
            for e in self.entries.iter_mut() {
                if e.tag == u64::MAX {
                    continue;
                }
                let start = (e.tag >> 2) & 0xffff_ffff;
                let end = start + if e.tag & 2 != 0 { 2 } else { 4 } * e.len as u64;
                if start < hi64 && end > lo64 {
                    e.tag = u64::MAX;
                    self.dropped += 1;
                }
            }
            return;
        }
        for k in 0..starts as u32 {
            let start = first.wrapping_add(2 * k);
            for thumb in [false, true] {
                if !thumb && start & 3 != 0 {
                    continue;
                }
                let slot = Self::slot_of(start, thumb, self.mask);
                let e = &mut self.entries[slot];
                let size = if thumb { 2 } else { 4 };
                if e.tag != u64::MAX && e.tag & !1 == Self::tag_of(start, thumb, false) && start.wrapping_add(size * e.len as u32) > lo {
                    e.tag = u64::MAX;
                    self.dropped += 1;
                }
            }
        }
    }

    /// a block's tag: its fetch address, Thumb or ARM, privileged or not
    fn tag_of(fetch: u32, thumb: bool, privileged: bool) -> u64 {
        ((fetch as u64) << 2) | (thumb as u64) << 1 | privileged as u64
    }

    fn slot_of(fetch: u32, thumb: bool, mask: usize) -> usize {
        (if thumb { (fetch >> 1) as usize ^ 1 } else { (fetch >> 2) as usize }) & mask
    }
}

impl Default for Blocks {
    fn default() -> Self {
        Self::new()
    }
}

/// entries with the JIT on: a block rebuilt is a block recompiled
pub const JIT_ENTRIES: usize = 16384;

/// The word ends a block: it changes the PC or the CPU's state, or may (a coprocessor's; on
/// ARMv6 not VFP's, cp10 and cp11, which only moves values and the flags).
fn ends_block(w: u32, v6: bool) -> bool {
    let cond = w >> 28;
    if cond == 15 {
        return true; // unconditional space: BLX immediate, PLD, CPS and the like
    }
    let op = (w >> 25) & 7;
    match op {
        // branches
        5 => true,
        // coprocessor transfers and operations, SWI
        6 | 7 => !(v6 && (w >> 24) & 0xf != 0xf && matches!((w >> 8) & 15, 10 | 11)),
        // LDM/STM: with the PC in the list, or the user-bank and SPSR forms
        4 => w & 0x8000 != 0 || w & 0x0040_0000 != 0,
        // loads to the PC
        2 | 3 => w & 0x0010_0000 != 0 && (w >> 12) & 15 == 15,
        _ => {
            // data processing and the miscellaneous space (BX, BLX, MSR, MRS, CLZ, the DSP
            // ops, multiplies, swaps, halfword transfers): a destination of the PC, or the
            // status-register and branch-exchange forms
            if w & 0x0F90_0000 == 0x0100_0000 && w & 0x0000_0090 != 0x0000_0090 {
                return true; // MRS, MSR, BX, BLX, the DSP ops, BKPT
            }
            if w & 0x0FB0_F000 == 0x0320_F000 {
                return true; // MSR immediate
            }
            (w >> 12) & 15 == 15
        }
    }
}

/// The Thumb halfword ends a block: a branch (conditional, B, BL's second half, BX/BLX), a write
/// to the PC (the high-register ops, POP with it), SWI, BKPT, the undefined space, CPS/SETEND.
fn thumb_ends_block(h: u32) -> bool {
    match h >> 8 {
        0xd0..=0xdf | 0xe0..=0xef | 0xf8..=0xff => true,
        0x47 | 0xbd | 0xbe | 0xb6 => true,
        0x44..=0x46 => h & 0x87 == 0x87,
        _ => false,
    }
}

/// Hosts without the JIT (it is aarch64 code): the same calls, doing nothing, so a front end
/// needn't ask which host it runs on.
#[cfg(not(target_arch = "aarch64"))]
impl Cpu {
    /// The JIT, where the host has one (aarch64); here nothing (the block cache still runs).
    pub fn enable_jit(&mut self) {}

    /// (blocks compiled, instructions translated natively, through exec): None without a JIT
    pub fn jit_stats(&self) -> Option<(u64, u64, u64)> {
        None
    }

    /// times the JIT's code buffer was thrown away: None without a JIT
    pub fn jit_resets(&self) -> Option<u64> {
        None
    }
}

impl Cpu {
    /// Use the block cache (run_block); palm-emu turns it on, and the E72's high-level mode can.
    pub fn enable_blocks(&mut self) {
        self.blocks = Some(Box::new(Blocks::new()));
    }

    /// The block cache, taken out of this CPU (None when it has none): to share one cache
    /// between CPUs that see the same code at the same addresses (the E72's threads, one Cpu
    /// each: put it into the one about to run, take it back after). The high-level mode never
    /// clears a cache for a CPU's own reasons, so a shared one stays warm.
    pub fn take_blocks(&mut self) -> Option<Box<Blocks>> {
        self.blocks.take()
    }

    /// Give this CPU a block cache (one taken from another, or Blocks::new()), or none.
    pub fn put_blocks(&mut self, blocks: Option<Box<Blocks>>) {
        self.blocks = blocks;
        // the JIT's memory tables were another CPU's (its bus, its view of memory)
        self.memory_changed();
    }

    /// The memory behind guest addresses moved or changed mapping (a chunk grown or freed, a
    /// different address space): the JIT's direct accesses look again (Bus::host_page).
    pub fn memory_changed(&mut self) {
        #[cfg(target_arch = "aarch64")]
        {
            let g = self.mem_gen;
            if let Some(j) = self.jit_mut() {
                j.flush_tlbs(g);
            }
        }
    }

    /// Code in [va, va + len) changed (a loader wrote it, an IMB): the blocks over it go, as
    /// an instruction cache invalidate takes them (blocks keep their words until told).
    pub fn code_changed(&mut self, va: u32, len: u32) {
        let lo = if va < 0x0200_0000 { va | self.pid } else { va };
        if let Some(b) = self.blocks.as_mut() {
            b.code_changed(lo, len);
        }
    }

    /// A line of the instruction cache invalidated (cp15 c7): the blocks that hold it go.
    pub(super) fn blocks_inval_line(&mut self, va: u32) {
        if let Some(b) = self.blocks.as_mut() {
            b.inval_line(va);
        }
        #[cfg(target_arch = "aarch64")]
        let pid = self.pid;
        #[cfg(target_arch = "aarch64")]
        if let Some(j) = self.jit_mut() {
            // (the jump caches hold PCs: with a process ID, the fetch address isn't one)
            if pid == 0 {
                j.jc_inval_line(va);
            } else {
                j.jc_clear();
            }
        }
    }

    /// (blocks built, blocks run, cache clears) since the start
    pub fn block_stats(&self) -> Option<(u64, u64, u64)> {
        self.blocks.as_ref().map(|b| (b.built, b.run, b.clears))
    }

    /// Run up to `max` instructions (at least one) from the block cache, block after block
    /// while each ends in a branch (an interrupt pending stops the chain, to be taken between
    /// blocks), or one by `step` when it's off or can't be used; the number run and the last
    /// instruction's event.
    pub fn run_block<B: Bus>(&mut self, bus: &mut B, max: u32) -> (u32, Event) {
        // (Thumb blocks in the high-level mode only for now: on the XScale, Thumb by step, as
        // before, so palm-emu's runs stay as they were)
        if self.blocks.is_none() || self.mmu_switch_cy != 0 || max <= 1 || (self.t && !self.hle) {
            return (1, self.step(bus));
        }
        // interrupts first, as step takes them (the high-level mode has none)
        if !self.hle {
            if bus.fiq() && !self.f {
                self.exception(VEC_FIQ, self.regs[PC].wrapping_add(4), MODE_FIQ, true);
            } else if bus.irq() && !self.i {
                self.exception(VEC_IRQ, self.regs[PC].wrapping_add(4), MODE_IRQ, false);
            }
        }
        let mut total = 0;
        loop {
            if self.mmu_switch_cy != 0 || (self.t && !self.hle) {
                return if total == 0 { (1, self.step(bus)) } else { (total, Event::None) };
            }
            let (n, ev, chain) = self.one_block(bus, max - total);
            total += n;
            if !chain || ev != Event::None || total >= max || (!self.hle && ((bus.fiq() && !self.f) || (bus.irq() && !self.i))) {
                return (total, ev);
            }
        }
    }

    /// One block from the cache (built if need be): the number run, the last event, and
    /// whether the next block may follow at once (it ended in a branch or ran to its end).
    fn one_block<B: Bus>(&mut self, bus: &mut B, max: u32) -> (u32, Event, bool) {
        let privileged = self.mode != MODE_USR;
        let pc = self.regs[PC];
        let fetch = if pc < 0x0200_0000 { pc | self.pid } else { pc };
        // Thumb blocks hold halfwords; the high-level mode fetches through the bus as step does
        let thumb = self.t;
        let size = if thumb { 2 } else { 4 };
        let tag = Blocks::tag_of(fetch, thumb, privileged);
        let mut blocks = self.blocks.take().unwrap();
        // (the high-level mode has no cache maintenance: a shared cache isn't dropped for one
        // CPU's code_gen, which only its reset moves)
        if !self.hle && blocks.gen != self.code_gen {
            blocks.clear();
            blocks.clears += 1;
            blocks.gen = self.code_gen;
            #[cfg(target_arch = "aarch64")]
            if let Some(j) = blocks.jit.as_mut() {
                j.reset();
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(j) = blocks.jit.as_mut() {
            if j.pid != self.pid {
                j.jc_clear();
                j.pid = self.pid;
            }
        }
        let slot = Blocks::slot_of(fetch, thumb, blocks.mask);
        if blocks.entries[slot].tag != tag {
            // build it: the words up to the page's end, BLOCK_MAX, or one that ends a block
            let mut len = 0usize;
            let mut words = [0u32; BLOCK_MAX];
            let v6 = self.arch == super::Arch::V6;
            while len < BLOCK_MAX {
                let va = fetch.wrapping_add(size * len as u32);
                if len > 0 && va & 0x3ff == 0 {
                    break; // a new (tiny) page: its own translation
                }
                let got = if self.hle { bus.read(pc.wrapping_add(size * len as u32), size).ok_or(10) } else { self.icache.fetch(&mut self.mmu, bus, va, size, privileged) };
                match got {
                    Ok(w) => {
                        words[len] = w;
                        len += 1;
                        if if thumb { thumb_ends_block(w) } else { ends_block(w, v6) } {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            if len == 0 {
                // the first word faults: step takes the prefetch abort
                self.blocks = Some(blocks);
                return (1, self.step(bus), false);
            }
            let e = &mut blocks.entries[slot];
            #[cfg(target_arch = "aarch64")]
            if e.tag != u64::MAX {
                if let Some(j) = blocks.jit.as_mut() {
                    // the block it replaces leaves the jump cache (by its PC)
                    let old = (e.tag >> 2) as u32;
                    j.jc_drop(if self.pid != 0 && old & 0xfe00_0000 == self.pid { old & 0x01ff_ffff } else { old });
                }
            }
            e.tag = tag;
            e.len = len as u8;
            e.words = words;
            e.epoch = 0;
            blocks.built += 1;
        }
        blocks.run += 1;
        // compiled code, when the JIT is on and the whole block may run
        #[cfg(target_arch = "aarch64")]
        if let Some(j) = blocks.jit.as_mut() {
            let e = &mut blocks.entries[slot];
            // (a misaligned PC, from a load into it, is left to the interpreter)
            // (Thumb only in the high-level mode, the only one with Thumb blocks)
            if (e.len as u32) <= max && pc & (size - 1) == 0 {
                if e.epoch != j.epoch || e.code_pc != pc {
                    let len = e.len as usize;
                    let code = match super::jit::compile(&e.words[..len], pc, privileged, thumb, j) {
                        Some(c) => Some(c),
                        None => {
                            // the buffer is full: start it over
                            j.reset();
                            super::jit::compile(&e.words[..len], pc, privileged, thumb, j)
                        }
                    };
                    if let Some((c, link)) = code {
                        e.code = c as usize;
                        e.link = link as usize;
                        e.epoch = j.epoch;
                        e.code_pc = pc;
                    }
                }
                if e.epoch == j.epoch && e.code_pc == pc {
                    let code = e.code as *const u8;
                    j.jc_set(pc, privileged, thumb, e.link);
                    self.blocks = Some(blocks);
                    return self.run_jit(bus, code, privileged, thumb, max);
                }
            }
        }
        let n = (blocks.entries[slot].len as usize).min(max as usize);
        let (mode, gen) = (self.mode, self.code_gen);
        self.blocks = Some(blocks);
        let mut here = pc;
        for k in 0..n {
            // read from the cache each time (no copy); nothing an instruction does empties it
            // before the next run_block
            let w = match self.blocks.as_ref() {
                Some(b) => b.entries[slot].words[k],
                None if k == 0 => return (1, self.step(bus), false),
                None => return (k as u32, Event::None, false),
            };
            self.cur_pc = here;
            let next = here.wrapping_add(size);
            self.regs[PC] = next;
            let ev = if thumb { self.exec_thumb(bus, w, privileged) } else { self.exec(bus, w, false, privileged, false) };
            // the high-level mode's event (a fault, an undefined word) is left pending, as step
            // returns it
            let ev = if self.pending != Event::None { std::mem::replace(&mut self.pending, Event::None) } else { ev };
            if ev != Event::None || self.t != thumb || self.mode != mode || self.code_gen != gen || self.mmu_switch_cy != 0 {
                return (k as u32 + 1, ev, false);
            }
            if self.regs[PC] != next {
                // a branch: the next block may follow
                return (k as u32 + 1, ev, true);
            }
            here = next;
        }
        (n as u32, Event::None, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// flat RAM for the high-level mode: code at CODE (read-only, so code can't change under
    /// the blocks), data above
    struct Ram(Vec<u8>);
    const CODE: u32 = 0x1000;
    const CODE_END: u32 = 0x1400;

    impl Bus for Ram {
        fn read(&mut self, pa: u32, size: u32) -> Option<u32> {
            let a = pa as usize;
            (a + size as usize <= self.0.len()).then(|| (0..size as usize).fold(0, |v, i| v | (self.0[a + i] as u32) << (8 * i)))
        }
        fn write(&mut self, pa: u32, size: u32, val: u32) -> bool {
            let a = pa as usize;
            if pa < 0x2000 || a + size as usize > self.0.len() {
                return false;
            }
            for i in 0..size as usize {
                self.0[a + i] = (val >> (8 * i)) as u8;
            }
            true
        }
        fn read_line(&mut self, pa: u32) -> Option<[u32; 8]> {
            let mut l = [0; 8];
            for (i, w) in l.iter_mut().enumerate() {
                *w = self.read(pa + 4 * i as u32, 4)?;
            }
            Some(l)
        }
        fn mrc(&mut self, _: u8, _: bool, _: u8, _: u8, _: u8, _: u8) -> Option<u32> {
            None
        }
        fn mcr(&mut self, _: u8, _: bool, _: u8, _: u8, _: u8, _: u8, _: u32) -> bool {
            false
        }
        fn irq(&self) -> bool {
            false
        }
        fn fiq(&self) -> bool {
            false
        }
        fn host_page(&mut self, pa: u32) -> Option<(*mut u8, bool)> {
            let a = pa as usize;
            (a + 1024 <= self.0.len()).then(|| (unsafe { self.0.as_mut_ptr().add(a) }, pa >= 0x2000))
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    fn state(c: &Cpu) -> ([u32; 16], u32) {
        (c.regs, c.cpsr())
    }

    /// The block cache against step, in the E72's high-level ARMv6 mode, on random ARM and
    /// Thumb code: the same state after every run_block (events taken as the E72 would: a SWI
    /// goes on, a fault or an undefined word ends the case).
    fn hle_against_step(jit: bool, seed: u64) {
        let mut r = Rng(seed);
        let cases = std::env::var("BLOCK_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
        let (mut thumb_runs, mut total, mut compiled) = (0u64, 0u64, 0u64);
        for case in 0..cases {
            let mut ram = Ram(vec![0; 0x20000]);
            let thumb = r.below(4) != 0;
            // code: random words, now and then a short branch back or forward
            for a in (CODE..CODE_END).step_by(4) {
                let w = if thumb {
                    let h = |r: &mut Rng| match r.below(12) {
                        0 => 0xd000 | r.below(14) << 8 | (r.below(16) as u8 as i8 as i32 - 8) as u32 & 0xff, // b<cond>
                        1 => 0xe000 | (r.below(40) as i32 - 24) as u32 & 0x7ff,                             // b
                        _ => r.next() & 0xffff,
                    };
                    h(&mut r) | h(&mut r) << 16
                } else if r.below(10) == 0 {
                    (r.below(15) << 28) | 0x0a00_0000 | (r.below(48) as i32 - 24) as u32 & 0x00ff_ffff
                } else {
                    r.next()
                };
                ram.0[a as usize..a as usize + 4].copy_from_slice(&w.to_le_bytes());
            }
            for a in (0x8000..0x9000).step_by(4) {
                let v = r.next();
                ram.0[a..a + 4].copy_from_slice(&v.to_le_bytes());
            }
            let start = CODE + 4 * r.below(64) + if thumb { 1 } else { 0 };
            let mut a = Cpu::new_arm1136_user(start);
            for i in 0..13 {
                a.regs[i] = 0x8000 + 4 * r.below(0x400);
            }
            a.regs[13] = 0x9800;
            // random flags, big-endian data now and then
            a.set_cpsr((a.cpsr() & 0x0fff_fdff) | r.below(16) << 28 | if r.below(5) == 0 { 0x200 } else { 0 });
            let mut b = Cpu::new_arm1136_user(start);
            b.regs = a.regs;
            b.set_cpsr(a.cpsr());
            // (the JIT exists on aarch64 hosts only; elsewhere the blocks alone)
            #[cfg(target_arch = "aarch64")]
            if jit {
                b.enable_jit();
            } else {
                b.enable_blocks();
            }
            #[cfg(not(target_arch = "aarch64"))]
            b.enable_blocks();
            let mut ram_b = Ram(ram.0.clone());
            let mut done = 0u32;
            'run: while done < 3000 {
                let max = 1 + r.below(64);
                let (n, ev) = b.run_block(&mut ram_b, max);
                assert!(n >= 1 && n <= max, "case {case}: ran {n} of {max}");
                let mut ev_a = Event::None;
                for _ in 0..n {
                    ev_a = a.step(&mut ram);
                    if ev_a != Event::None && !matches!(ev_a, Event::Swi(_)) {
                        break;
                    }
                }
                assert_eq!(ev_a, ev, "case {case} at {done}: event; at {:08x} word {:08x}, a regs {:08x?} b regs {:08x?} cpsr {:08x}", a.regs[PC], ram.read(a.regs[PC] & !1, 4).unwrap_or(0), a.regs, b.regs, a.cpsr());
                assert_eq!(state(&a), state(&b), "case {case} at {done} (+{n}): state");
                done += n;
                total += n as u64;
                thumb_runs += b.t as u64;
                let pc = b.regs[PC];
                if !matches!(ev, Event::None | Event::Swi(_)) || !(CODE..CODE_END).contains(&pc) {
                    break 'run;
                }
            }
            assert!(ram.0 == ram_b.0, "case {case}: memory");
            #[cfg(target_arch = "aarch64")]
            if jit {
                compiled += b.jit_stats().map_or(0, |s| s.1);
            }
        }
        if jit {
            assert!(compiled > 0, "nothing translated");
        }
        eprintln!("{total} instructions compared, {thumb_runs} runs ended in Thumb, {compiled} words translated");
        assert!(thumb_runs > 0);
    }

    #[test]
    fn hle_blocks_match_step() {
        hle_against_step(false, 0x2545_f491_4f6c_dd1d);
    }

    /// the same with the JIT (aarch64 hosts)
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn hle_jit_matches_step() {
        hle_against_step(true, 0x2545_f491_4f6c_dd1d);
        hle_against_step(true, 0x1234_5678_9abc_def1);
    }

    fn random_thumb(r: &mut Rng, ram: &mut Ram, lo: u32, hi: u32) {
        for a in (lo..hi).step_by(2) {
            let h = match r.below(12) {
                0 => 0xd000 | r.below(14) << 8 | (r.below(16) as u8 as i8 as i32 - 8) as u32 & 0xff,
                1 => 0xe000 | (r.below(40) as i32 - 24) as u32 & 0x7ff,
                _ => r.next() & 0xffff,
            };
            ram.0[a as usize..a as usize + 2].copy_from_slice(&(h as u16).to_le_bytes());
        }
    }

    /// As the E72 runs: a thread per Cpu, one cache shared between them (put in for a slice,
    /// taken back after), code rewritten between slices with code_changed; against step.
    #[test]
    fn hle_shared_blocks_match_step() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let cases = std::env::var("BLOCK_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        let mut rewrites = 0;
        for case in 0..cases {
            let mut ram = Ram(vec![0; 0x20000]);
            let regions = [(0x1000u32, 0x1200u32), (0x1200, 0x1400)];
            for &(lo, hi) in &regions {
                random_thumb(&mut r, &mut ram, lo, hi);
            }
            for a in (0x8000..0x9000).step_by(4) {
                let v = r.next();
                ram.0[a..a + 4].copy_from_slice(&v.to_le_bytes());
            }
            let mut ram_b = Ram(ram.0.clone());
            // two threads: their step copies (a) and block copies (b)
            let mut a: Vec<Cpu> = Vec::new();
            let mut b: Vec<Cpu> = Vec::new();
            for &(lo, _) in &regions {
                let mut c = Cpu::new_arm1136_user(lo + 2 * r.below(64) + 1);
                for i in 0..13 {
                    c.regs[i] = 0x8000 + 4 * r.below(0x400);
                }
                c.regs[13] = 0x9800 + 0x400 * a.len() as u32;
                let mut d = Cpu::new_arm1136_user(c.regs[PC] | 1);
                d.regs = c.regs;
                d.set_cpsr(c.cpsr());
                a.push(c);
                b.push(d);
            }
            let mut shared = Some(Box::new(Blocks::new()));
            let mut live = [true, true];
            for slice in 0..40 {
                let t = slice % 2;
                if !live[t] {
                    continue;
                }
                if slice % 11 == 10 {
                    // both regions rewritten, told as one range larger than the cache's
                    // slots (each entry looked at)
                    for &(lo, hi) in &regions {
                        random_thumb(&mut r, &mut ram, lo, hi);
                        ram_b.0[lo as usize..hi as usize].copy_from_slice(&ram.0[lo as usize..hi as usize]);
                    }
                    shared.as_mut().unwrap().code_changed(0x0000, 0x8000);
                    rewrites += 1;
                } else if slice % 7 == 6 {
                    // the loader puts new code where thread 0 runs
                    let (lo, hi) = regions[0];
                    random_thumb(&mut r, &mut ram, lo, hi);
                    ram_b.0[lo as usize..hi as usize].copy_from_slice(&ram.0[lo as usize..hi as usize]);
                    shared.as_mut().unwrap().code_changed(lo, hi - lo);
                    rewrites += 1;
                }
                b[t].put_blocks(shared.take());
                let slice_len = 50 + r.below(200);
                let mut done = 0;
                while done < slice_len {
                    let (n, ev) = b[t].run_block(&mut ram_b, slice_len - done);
                    let mut ev_a = Event::None;
                    for _ in 0..n {
                        ev_a = a[t].step(&mut ram);
                        if ev_a != Event::None && !matches!(ev_a, Event::Swi(_)) {
                            break;
                        }
                    }
                    assert_eq!(ev_a, ev, "case {case} slice {slice}: event");
                    assert_eq!(state(&a[t]), state(&b[t]), "case {case} slice {slice}: state");
                    done += n;
                    let pc = b[t].regs[PC];
                    if !matches!(ev, Event::None | Event::Swi(_)) || !(CODE..CODE_END).contains(&pc) {
                        live[t] = false;
                        break;
                    }
                }
                shared = b[t].take_blocks();
                assert!(shared.is_some());
            }
            assert!(ram.0 == ram_b.0, "case {case}: memory");
        }
        assert!(rewrites > 0);
    }

    #[test]
    fn block_ends() {
        assert!(ends_block(0xea00_0010, false)); // b
        assert!(ends_block(0xeb00_0010, false)); // bl
        assert!(ends_block(0xe12f_ff1e, false)); // bx lr
        assert!(ends_block(0xe8bd_8010, false)); // ldmfd sp!, {r4, pc}
        assert!(ends_block(0xe59f_f004, false)); // ldr pc, [pc, #4]
        assert!(ends_block(0xe1a0_f00e, false)); // mov pc, lr
        assert!(ends_block(0xee07_0e10, false)); // mcr p14
        assert!(ends_block(0xef00_0000, false)); // swi
        assert!(ends_block(0xe129_f000, false)); // msr cpsr_fc, r0
        assert!(ends_block(0xe10f_0000, false)); // mrs r0, cpsr
        assert!(!ends_block(0xe3a0_0001, false)); // mov r0, #1
        assert!(!ends_block(0xe591_0000, false)); // ldr r0, [r1]
        assert!(!ends_block(0xe92d_4010, false)); // stmfd sp!, {r4, lr}
        assert!(!ends_block(0xe001_0291, false)); // mul r1, r1, r2
        assert!(!ends_block(0xe1d0_00b2, false)); // ldrh r0, [r0, #2]
        // ARMv6: VFP stays in a block, other coprocessors and SWI don't
        assert!(!ends_block(0xee30_0a01, true)); // fadds s0, s0, s2
        assert!(!ends_block(0xed90_0a00, true)); // flds s0, [r0]
        assert!(ends_block(0xee30_0a01, false));
        assert!(ends_block(0xee07_0f15, true)); // mcr p15
        assert!(ends_block(0xef00_0000, true)); // swi
        // Thumb
        assert!(thumb_ends_block(0xd0fe)); // beq
        assert!(thumb_ends_block(0xe7fe)); // b
        assert!(thumb_ends_block(0xdf05)); // swi 5
        assert!(thumb_ends_block(0xf800)); // bl, second half
        assert!(!thumb_ends_block(0xf000)); // bl, first half
        assert!(thumb_ends_block(0x4770)); // bx lr
        assert!(thumb_ends_block(0xbd10)); // pop {r4, pc}
        assert!(!thumb_ends_block(0xb510)); // push {r4, lr}
        assert!(thumb_ends_block(0x46f7)); // mov pc, lr
        assert!(!thumb_ends_block(0x4640)); // mov r0, r8
        assert!(!thumb_ends_block(0x1840)); // adds r0, r0, r1
    }
}
