//! A JIT for the block cache (block.rs), on aarch64 hosts: each block's ARM words become host
//! code that runs them. Opt-in (`Cpu::enable_jit`, which turns the blocks on too); never in the
//! high-level mode.
//!
//! - Guest registers: the ones a block uses most (up to ten) are held in host registers from
//!   its entry, written back to the Cpu (`regs`) before anything outside the code reads them
//!   (a call to the interpreter or a memory helper, an exit, a link) and loaded again after a
//!   call; the rest are loaded and stored around each instruction. The guest's N, Z, C and V
//!   live in the host's NZCV while a block runs (ARM's and AArch64's condition codes, and
//!   their carry for subtraction, are the same), loaded from the Cpu's flags at entry and
//!   written back at exit and around every call out.
//! - Translated natively: data processing with an immediate or a register shifted by an
//!   immediate (not with the PC as destination, not RRX or a shift of 32), conditional
//!   execution, B and BL, single loads and stores (below). Anything else is run by the
//!   interpreter's `exec` for that one instruction (helper_exec), with the PC and flags as
//!   `exec` expects them; it reports whether the block goes on, stops (an event, a mode, Thumb
//!   or code_gen change) or branched.
//! - Linking: a block that ends (its last word, a branch, an interpreted branch) goes straight
//!   on to the next block's code when that block has run before (the jump cache: a guest PC
//!   to its code, by privilege), at least BLOCK_MAX instructions of the run's budget are left,
//!   and no call out of the code saw an interrupt pending that the CPU would take (run_block
//!   takes those between blocks; native code can't raise one or unmask it). The jump cache
//!   loses a block's entry when the block goes (a line invalidated, its slot reused) and is
//!   emptied when all go and when the process ID changes.
//! - The code returns the number of instructions run (its low word) and how it ended (the high
//!   word: 0 its end, 1 stopped, 2 a branch), with regs[PC] set for the next instruction.
//! - Memory: single loads and stores first look in the JIT's own tables (one for reads, one
//!   for writes: a guest 1 KB page and privilege to a host address), filled by the slow
//!   helpers when an aligned access went to plain memory (Bus::host_page: RAM, ROM for
//!   reads), and read or write the host's memory directly on a hit; anything else (a miss,
//!   unaligned, a device) goes through the helpers. The tables are emptied whenever mem_gen
//!   moves (translation, domains, the control register, the process ID): at a run's start,
//!   and after an interpreted instruction that moved it (the block goes on, as the
//!   interpreter's would).
//! - Code lives in a buffer (jit_asm.rs) thrown away whole when full and whenever the blocks
//!   are all dropped; a block's code is good while its `epoch` is the buffer's.
//! - The high-level mode (the E72's ARM1136): its events stay pending and return as `step`
//!   returns them; loads and stores off the fast path are the CPU's own (ARMv6's unaligned and
//!   big-endian forms); big-endian data never takes the fast path. Thumb blocks: each
//!   halfword's ARM form (thumb_arm, exec_thumb's decode) through the same translation, the PC
//!   reading as the address + 4 (word-aligned for the PC-relative forms); B<cond>, B and both
//!   halves of BL natively; the rest through exec_thumb.
//! - JIT_REGS=0 and JIT_LINK=0 turn the register cache and linking off (for comparisons).

use super::{Arch, Cpu, Event, BLOCK_MAX, PC};
use crate::jit_asm::{Asm, CodeBuf, ASR, LSL, LSR, ROR};
use crate::Bus;
use std::mem::offset_of;

/// what the code is handed: the CPU, the bus, the interpreter's entry for one instruction, and
/// where an event from it is left
#[repr(C)]
pub struct JitCtx {
    pub cpu: *mut Cpu,
    pub bus: *mut u8,
    pub exec: usize,
    /// the Cpu's registers and its first flag (the code's two bases: the Cpu is large)
    pub regs: *mut u32,
    pub flags: *mut u8,
    /// the memory helpers: a word (rotated as LDR reads it), a byte; stores of each; a data
    /// abort
    pub load_word: usize,
    pub load_byte: usize,
    pub store_word: usize,
    pub store_byte: usize,
    pub abort: usize,
    /// the interpreter for an LDM or STM (helper_block)
    pub block: usize,
    /// the memory tables (Jit::rtlb, wtlb)
    pub rtlb: *mut TlbE,
    pub wtlb: *mut TlbE,
    /// the jump cache for this privilege
    pub jcache: *mut JcE,
    /// the run's budget in instructions, and set (by a helper) when a block must not link on
    pub max: u32,
    pub nolink: u32,
    pub privileged: bool,
    /// the block is Thumb (the helpers run exec_thumb, the PC moves by 2)
    pub thumb: bool,
    pub ev: Event,
}

/// a memory table's entry: the guest page (va & !0x3ff) | 2 | privileged (0: empty), and what
/// to add to a guest address in it for the host's
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TlbE {
    tag: u32,
    _pad: u32,
    add: u64,
}

/// a jump cache entry: a block's PC (JC_EMPTY: none) and its code's linked entry
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JcE {
    tag: u32,
    _pad: u32,
    code: usize,
}

const TLB_N: usize = 1024;
const JC_N: usize = 4096;
/// an empty jump cache entry's tag (misaligned: no block's PC; the code checks a target's
/// alignment first)
const JC_EMPTY: u32 = 1;

pub struct Jit {
    rtlb: Vec<TlbE>,
    wtlb: Vec<TlbE>,
    /// an empty table, for big-endian data
    none: Vec<TlbE>,
    /// the Cpu's mem_gen when the tables were last emptied
    mem_gen: u32,
    /// the table entries filled since they were last emptied (bit 15: the write table)
    filled: Vec<u16>,
    /// jump caches: ARM user, ARM privileged, Thumb user, Thumb privileged
    jc: [Vec<JcE>; 4],
    /// the process ID the jump caches are for
    pub(super) pid: u32,
    pub buf: CodeBuf,
    pub epoch: u32,
    cache_regs: bool,
    link: bool,
    /// times the code buffer was thrown away (full, or the blocks all dropped)
    pub resets: u64,
    /// blocks compiled, and instructions translated natively and through exec
    pub compiled: u64,
    pub native: u64,
    pub interpreted: u64,
}

/// the code buffer: 32 MB, or JIT_BUF_MB (when it fills, everything compiled is thrown away and
/// recompiled as it runs again: Jit::resets)
fn buf_bytes() -> usize {
    std::env::var("JIT_BUF_MB").ok().and_then(|v| v.parse::<usize>().ok()).filter(|m| (1..=4096).contains(m)).unwrap_or(32) << 20
}

// host registers
const CTX: u32 = 20; // x20: the JitCtx
const CPU: u32 = 19; // x19: the Cpu's registers
const FLAGS: u32 = 23; // x23: the Cpu's flags (their lowest address)
const EA: u32 = 24; // w24: a transfer's address, kept across its helper call
const WB: u32 = 25; // w25: its base register's new value
const SAVED: u32 = 26; // x26: the host's NZCV (the guest's flags) across a memory helper
const OFF: u32 = 27; // w27: a transfer's register offset, across its helper call
const COUNT: u32 = 21; // w21: instructions run (across linked blocks)
const STATUS: u32 = 22; // w22: how it ended
const T0: u32 = 0;
const T1: u32 = 1;
const T2: u32 = 2;
const F: u32 = 9; // flags scratch
const F1: u32 = 10;
const F2: u32 = 11;
const SCRATCH: u32 = 17; // the memory fast path's
/// the host registers guest registers are held in (caller-saved: written back and reloaded
/// around calls)
const POOL: [u32; 10] = [3, 4, 5, 6, 7, 8, 12, 13, 14, 15];

fn regs_off(r: u32) -> u32 {
    4 * r
}

fn flags_base() -> usize {
    [offset_of!(Cpu, n), offset_of!(Cpu, z), offset_of!(Cpu, c), offset_of!(Cpu, v)].into_iter().min().unwrap()
}

/// the flags' offsets from the lowest of them
fn flag_offs() -> [u32; 4] {
    let b = flags_base();
    [offset_of!(Cpu, n), offset_of!(Cpu, z), offset_of!(Cpu, c), offset_of!(Cpu, v)].map(|o| (o - b) as u32)
}

/// the offsets the code needs fit its load and store forms
fn offsets_fit() -> bool {
    flag_offs().iter().all(|o| *o < 4096)
        && [
            offset_of!(JitCtx, exec),
            offset_of!(JitCtx, cpu),
            offset_of!(JitCtx, regs),
            offset_of!(JitCtx, flags),
            offset_of!(JitCtx, load_word),
            offset_of!(JitCtx, load_byte),
            offset_of!(JitCtx, store_word),
            offset_of!(JitCtx, store_byte),
            offset_of!(JitCtx, abort),
            offset_of!(JitCtx, block),
            offset_of!(JitCtx, rtlb),
            offset_of!(JitCtx, wtlb),
            offset_of!(JitCtx, jcache),
        ]
        .iter()
        .all(|o| o % 8 == 0)
        && offset_of!(JitCtx, max) % 4 == 0
        && offset_of!(JitCtx, nolink) % 4 == 0
}

fn env_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| v != "0")
}

impl Jit {
    pub fn new() -> Option<Jit> {
        if !offsets_fit() {
            return None;
        }
        let empty = JcE { tag: JC_EMPTY, _pad: 0, code: 0 };
        Some(Jit {
            rtlb: vec![TlbE::default(); TLB_N],
            wtlb: vec![TlbE::default(); TLB_N],
            none: vec![TlbE::default(); TLB_N],
            mem_gen: u32::MAX,
            filled: Vec::new(),
            jc: [vec![empty; JC_N], vec![empty; JC_N], vec![empty; JC_N], vec![empty; JC_N]],
            pid: 0,
            buf: CodeBuf::new(buf_bytes())?,
            epoch: 1,
            cache_regs: env_on("JIT_REGS"),
            link: env_on("JIT_LINK"),
            resets: 0,
            compiled: 0,
            native: 0,
            interpreted: 0,
        })
    }

    /// the memory tables emptied (the entries filled since the last time, when there are few)
    fn clear_tlbs(&mut self) {
        if self.filled.len() > TLB_N / 4 {
            self.rtlb.iter_mut().for_each(|e| e.tag = 0);
            self.wtlb.iter_mut().for_each(|e| e.tag = 0);
        } else {
            for &i in &self.filled {
                let t = if i & 0x8000 != 0 { &mut self.wtlb } else { &mut self.rtlb };
                t[(i & 0x7fff) as usize].tag = 0;
            }
        }
        self.filled.clear();
    }

    /// the tables emptied now, for the Cpu's mem_gen (memory moved, another CPU took the blocks)
    pub(super) fn flush_tlbs(&mut self, mem_gen: u32) {
        self.clear_tlbs();
        self.mem_gen = mem_gen;
    }

    /// the tables made good for the Cpu's mem_gen
    pub(super) fn sync_tlbs(&mut self, mem_gen: u32) {
        if self.mem_gen != mem_gen {
            self.clear_tlbs();
            self.mem_gen = mem_gen;
        }
    }

    /// everything compiled thrown away
    pub fn reset(&mut self) {
        self.resets += 1;
        self.buf.reset();
        self.epoch = self.epoch.wrapping_add(1).max(1);
        self.jc_clear();
    }

    pub(super) fn jc_clear(&mut self) {
        for t in self.jc.iter_mut() {
            t.iter_mut().for_each(|e| e.tag = JC_EMPTY);
        }
    }

    /// the block at `pc` (run with `privileged`) has code with its linked entry at `link`
    pub(super) fn jc_set(&mut self, pc: u32, privileged: bool, thumb: bool, link: usize) {
        let e = &mut self.jc[privileged as usize + 2 * thumb as usize][((pc >> if thumb { 1 } else { 2 }) as usize) & (JC_N - 1)];
        e.tag = pc;
        e.code = link;
    }

    /// the block at `pc` is gone (from either privilege's cache)
    pub(super) fn jc_drop(&mut self, pc: u32) {
        for (n, t) in self.jc.iter_mut().enumerate() {
            // (ARM's tables by word, Thumb's by halfword)
            let i = ((pc >> if n >= 2 { 1 } else { 2 }) as usize) & (JC_N - 1);
            if t[i].tag == pc {
                t[i].tag = JC_EMPTY;
            }
        }
    }

    /// the blocks that could hold a word of the 32-byte line at `va` are gone (as
    /// Blocks::inval_line drops them)
    pub(super) fn jc_inval_line(&mut self, va: u32) {
        let line = va & !31;
        let first = line.wrapping_sub(4 * (BLOCK_MAX as u32 - 1));
        for k in 0..(BLOCK_MAX as u32 - 1 + 8) {
            self.jc_drop(first.wrapping_add(4 * k));
        }
    }
}

/// guest flags (the Cpu's bools) into the host's NZCV
fn load_flags(a: &mut Asm) {
    let [n, z, c, v] = flag_offs();
    a.ldrb(F, FLAGS, n);
    a.ldrb(F1, FLAGS, z);
    a.logic(1, false, F, 31, F, LSL, 31); // F = n << 31
    a.logic(1, false, F, F, F1, LSL, 30);
    a.ldrb(F1, FLAGS, c);
    a.logic(1, false, F, F, F1, LSL, 29);
    a.ldrb(F1, FLAGS, v);
    a.logic(1, false, F, F, F1, LSL, 28);
    a.msr_nzcv(F);
}

/// the host's NZCV back into the guest flags
fn store_flags(a: &mut Asm) {
    let [n, z, c, v] = flag_offs();
    a.mrs_nzcv(F);
    for (bit, off) in [(31, n), (30, z), (29, c), (28, v)] {
        a.ubfx(F1, F, bit, 1);
        a.strb(F1, FLAGS, off);
    }
}

/// Where a block's guest registers are while its code runs: in a host register (`host`, 0 for
/// none) or the Cpu's `regs`; `written`, the held ones written so far in the block (at a point
/// in the code, more than its writes there: the code only runs forward, and a held register
/// not written yet still holds the Cpu's value).
struct Regs {
    host: [u32; 16],
    held: Vec<u32>,
    written: u16,
    /// what the PC reads as in the instruction being translated (ARM: its address + 8; Thumb:
    /// + 4, word-aligned for the PC-relative forms)
    pcr: u32,
}

impl Regs {
    /// the registers named by two or more of the block's words, the most named first
    fn choose(words: &[u32], on: bool) -> Regs {
        let mut r = Regs { host: [0; 16], held: Vec::new(), written: 0, pcr: 0 };
        if !on {
            return r;
        }
        let mut uses = [0u32; 15];
        for &w in words {
            if w >> 28 == 15 || (w >> 25) & 7 == 5 {
                continue;
            }
            let seen = [(w >> 16) & 15, (w >> 12) & 15, (w >> 8) & 15, w & 15].iter().fold(0u16, |m, r| m | 1 << r);
            for (g, u) in uses.iter_mut().enumerate() {
                *u += (seen >> g) as u32 & 1;
            }
        }
        let mut order: Vec<u32> = (0..15).filter(|&g| uses[g as usize] >= 2).collect();
        order.sort_by_key(|&g| std::cmp::Reverse(uses[g as usize]));
        order.truncate(POOL.len());
        for (i, &g) in order.iter().enumerate() {
            r.host[g as usize] = POOL[i];
        }
        r.held = order;
        r
    }

    /// the host register with guest register `r`: its own, or `scratch` loaded (the PC reads
    /// as the instruction's address + 8)
    fn src(&self, a: &mut Asm, scratch: u32, r: u32) -> u32 {
        if r == 15 {
            a.mov_imm_w(scratch, self.pcr);
            scratch
        } else if self.host[r as usize] != 0 {
            self.host[r as usize]
        } else {
            a.ldr_w(scratch, CPU, regs_off(r));
            scratch
        }
    }

    /// guest register r (not the PC) = w(src)
    fn put(&mut self, a: &mut Asm, src: u32, r: u32) {
        let h = self.host[r as usize];
        if h != 0 {
            if h != src {
                a.mov_w(h, src);
            }
            self.written |= 1 << r;
        } else {
            a.str_w(src, CPU, regs_off(r));
        }
    }

    /// the register a result for guest register r may be made in: its own when held
    fn dest(&self, r: u32, or: u32) -> u32 {
        if r != 15 && self.host[r as usize] != 0 { self.host[r as usize] } else { or }
    }

    /// the held registers written (by `mask`) back to the Cpu
    fn store(&self, a: &mut Asm, mask: u16) {
        for &g in &self.held {
            if mask & (1 << g) != 0 {
                a.str_w(self.host[g as usize], CPU, regs_off(g));
            }
        }
    }

    /// every held register from the Cpu
    fn load(&self, a: &mut Asm) {
        for &g in &self.held {
            a.ldr_w(self.host[g as usize], CPU, regs_off(g));
        }
    }
}

/// The shifter operand of a data-processing word: the host register holding it (w(T1), or a
/// held register as it is), and how to get its carry-out for a logical op that sets flags:
/// None to leave C, Some(Ok(bit)) a constant, Some(Err((reg, bit))) a bit of a register. None
/// when the form isn't translated (a register shift, RRX, a shift of 32).
#[allow(clippy::type_complexity)]
fn operand2(a: &mut Asm, rc: &Regs, w: u32) -> Option<(u32, Option<Result<u32, (u32, u32)>>)> {
    if w & 0x0200_0000 != 0 {
        let rot = (w >> 7) & 0x1e;
        let val = (w & 0xff).rotate_right(rot);
        a.mov_imm_w(T1, val);
        return Some((T1, if rot == 0 { None } else { Some(Ok(val >> 31)) }));
    }
    if w & 0x10 != 0 {
        return None; // shifted by a register
    }
    let rm = w & 15;
    let kind = (w >> 5) & 3;
    let n = (w >> 7) & 31;
    if matches!((kind, n), (1 | 2 | 3, 0)) {
        return None; // LSR/ASR #32, RRX
    }
    let m = rc.src(a, T2, rm);
    match (kind, n) {
        (0, 0) => Some((m, None)),
        (0, n) => {
            a.logic(1, false, T1, 31, m, LSL, n);
            Some((T1, Some(Err((m, 32 - n)))))
        }
        (1, n) => {
            a.logic(1, false, T1, 31, m, LSR, n);
            Some((T1, Some(Err((m, n - 1)))))
        }
        (2, n) => {
            a.logic(1, false, T1, 31, m, ASR, n);
            Some((T1, Some(Err((m, n - 1)))))
        }
        _ => {
            a.logic(1, false, T1, 31, m, ROR, n);
            Some((T1, Some(Err((m, n - 1)))))
        }
    }
}

/// A data-processing word, natively; false when it isn't translated (nothing emitted then
/// that matters: the caller drops back to exec).
fn data_processing(a: &mut Asm, rc: &mut Regs, w: u32) -> bool {
    let op = (w >> 21) & 15;
    let s = w & 0x0010_0000 != 0;
    let rn = (w >> 16) & 15;
    let rd = (w >> 12) & 15;
    if w & 0x0e00_0000 != 0x0200_0000 && w & 0x0e00_0000 != 0 {
        return false;
    }
    // the miscellaneous space (MRS, MSR, BX, CLZ, the DSP ops) and multiplies, swaps and
    // halfword transfers
    if (8..=11).contains(&op) && !s {
        return false;
    }
    if w & 0x0200_0000 == 0 && w & 0x90 == 0x90 {
        return false;
    }
    if rd == 15 {
        return false; // writes the PC (or, with S, the old TSTP-style forms)
    }
    let start = a.pos();
    let Some((m, carry)) = operand2(a, rc, w) else {
        a.code.truncate(start);
        return false;
    };
    let logical = matches!(op, 0 | 1 | 8 | 9 | 12 | 13 | 14 | 15);
    let nreg = if matches!(op, 13 | 15) { 31 } else { rc.src(a, T0, rn) };
    // the result in its own register, unless the flags still need the operands after it
    let res = if logical && s { T0 } else { rc.dest(rd, T0) };
    match op {
        0 | 8 => a.logic(0, false, res, nreg, m, LSL, 0),
        1 | 9 => a.logic(2, false, res, nreg, m, LSL, 0),
        12 => a.logic(1, false, res, nreg, m, LSL, 0),
        13 => a.mov_w(res, m),
        14 => a.logic(0, true, res, nreg, m, LSL, 0),
        15 => a.logic(1, true, res, 31, m, LSL, 0),
        2 => a.addsub(if s { 3 } else { 2 }, res, nreg, m, LSL, 0),
        3 => a.addsub(if s { 3 } else { 2 }, res, m, nreg, LSL, 0),
        4 => a.addsub(if s { 1 } else { 0 }, res, nreg, m, LSL, 0),
        5 => a.adcsbc(if s { 1 } else { 0 }, res, nreg, m),
        6 => a.adcsbc(if s { 3 } else { 2 }, res, nreg, m),
        7 => a.adcsbc(if s { 3 } else { 2 }, res, m, nreg),
        10 => a.addsub(3, 31, nreg, m, LSL, 0),
        11 => a.addsub(1, 31, nreg, m, LSL, 0),
        _ => unreachable!(),
    }
    if logical && s {
        // N and Z from the result, C the shifter's carry (or kept), V kept
        a.mrs_nzcv(F);
        match carry {
            None => {}
            Some(Ok(bit)) => {
                a.mov_imm_w(F1, bit);
                a.bfi(F, F1, 29, 1);
            }
            Some(Err((reg, bit))) => {
                a.ubfx(F1, reg, bit, 1);
                a.bfi(F, F1, 29, 1);
            }
        }
        a.lsr_imm(F1, res, 31);
        a.bfi(F, F1, 31, 1);
        a.cmp_zero(res);
        a.cset(F2, 0);
        a.bfi(F, F2, 30, 1);
        a.msr_nzcv(F);
    }
    if !(8..=11).contains(&op) {
        rc.put(a, res, rd);
    }
    true
}

/// A single LDR, STR, LDRB or STRB, natively (the address and writeback here, the access
/// through a helper); false when it isn't translated: LDRT/STRT, a load into the PC, a
/// register offset shifted by 32 or RRX, writeback with the PC as base. A fault exits the block
/// (to `exit_flagged`) after the data abort is taken, as exec would.
#[allow(clippy::too_many_arguments)]
fn single_transfer(a: &mut Asm, rc: &mut Regs, w: u32, pc: u32, k: usize, exit_flagged: usize, privileged: bool) -> bool {
    if (w >> 26) & 3 != 1 {
        return false;
    }
    let reg_off = w & 0x0200_0000 != 0;
    if reg_off && w & 0x10 != 0 {
        return false; // the media space
    }
    let p = w & 0x0100_0000 != 0;
    let u = w & 0x0080_0000 != 0;
    let byte = w & 0x0040_0000 != 0;
    let wb = w & 0x0020_0000 != 0;
    let load = w & 0x0010_0000 != 0;
    let rn = (w >> 16) & 15;
    let rd = (w >> 12) & 15;
    if !p && wb {
        return false; // LDRT/STRT
    }
    if load && rd == 15 {
        return false;
    }
    let writeback = !p || wb;
    if writeback && rn == 15 {
        return false;
    }
    if reg_off && (w >> 7) & 31 == 0 && (w >> 5) & 3 != 0 {
        return false; // LSR/ASR #32, RRX
    }
    // the offset in w(T1)
    if reg_off {
        let sh = (w >> 7) & 31;
        let kind = (w >> 5) & 3;
        // (an offset register of the PC reads as exec reads it there: the address + 4)
        let m = if w & 15 == 15 {
            a.mov_imm_w(T2, pc.wrapping_add(4));
            T2
        } else {
            rc.src(a, T2, w & 15)
        };
        a.logic(1, false, T1, 31, m, [LSL, LSR, ASR, ROR][kind as usize], sh);
    } else {
        a.mov_imm_w(T1, w & 0xfff);
    }
    let base = rc.src(a, T0, rn);
    // EA: base ± offset before (pre-indexed) or base (post-indexed); WB: base ± offset
    let op = if u { 0 } else { 2 };
    a.addsub(op, WB, base, T1, LSL, 0);
    if p {
        a.mov_w(EA, WB);
    } else {
        a.mov_w(EA, base);
    }
    if reg_off {
        a.mov_w(OFF, T1);
    }
    // a store's value: where it is (w2 for the helper); a load's destination
    let val = if load { 0 } else { rc.src(a, T2, rd) };
    let dst = if load { rc.dest(rd, T0) } else { 0 };
    // the fast path: the table entry for EA's page; on a hit (and aligned) the host's memory
    // (no flags touched: the guest's are in NZCV)
    let slow = a.label();
    let done = a.label();
    a.ubfx(F, EA, 10, 10);
    a.ldr_x(F1, CTX, if load { offset_of!(JitCtx, rtlb) } else { offset_of!(JitCtx, wtlb) } as u32);
    a.add_x_lsl(F1, F1, F, 4);
    a.ldr_w(F2, F1, 0);
    a.and_page(SCRATCH, EA);
    a.orr_2_or_3(SCRATCH, SCRATCH, privileged);
    a.logic(2, false, SCRATCH, SCRATCH, F2, LSL, 0);
    a.cbnz_w(SCRATCH, slow);
    if !byte {
        a.and3(SCRATCH, EA);
        a.cbnz_w(SCRATCH, slow);
    }
    a.ldr_x(F1, F1, 8);
    a.mem_reg(load, byte, if load { dst } else { val }, F1, EA);
    a.b(done);
    a.bind(slow);
    // the held registers written back first: the call may change any caller-saved register
    // (and an abort reads them all)
    if !load && val != 2 {
        a.mov_w(2, val);
    }
    rc.store(a, rc.written);
    a.mov_x(0, CTX);
    a.mov_w(1, EA);
    let helper = match (load, byte) {
        (true, false) => offset_of!(JitCtx, load_word),
        (true, true) => offset_of!(JitCtx, load_byte),
        (false, false) => offset_of!(JitCtx, store_word),
        (false, true) => offset_of!(JitCtx, store_byte),
    };
    a.ldr_x(16, CTX, helper as u32);
    // the guest's flags kept across the call (a helper may change the host's)
    a.mrs_nzcv(SAVED);
    a.blr(16);
    a.msr_nzcv(SAVED);
    // a fault: bits 32-39 the status, bit 40 set
    let ok = a.label();
    let fault = a.label();
    a.lsr_x_imm(F, 0, 32);
    a.cbnz_w(F, fault);
    rc.load(a);
    if load && dst != 0 {
        a.mov_w(dst, 0);
    }
    a.bind(done);
    if load {
        rc.put(a, dst, rd);
    }
    // writeback, as exec does it: only for an offset that isn't zero
    if writeback && (reg_off || w & 0xfff != 0) {
        let no_wb = a.label();
        if reg_off {
            a.cbz_w(OFF, no_wb);
        }
        rc.put(a, WB, rn);
        a.bind(no_wb);
    }
    a.b(ok);
    a.bind(fault);
    store_flags(a);
    a.mov_x(0, CTX);
    a.mov_w(1, EA);
    a.ubfx(2, F, 0, 8);
    a.mov_imm_w(3, pc);
    a.ldr_x(16, CTX, offset_of!(JitCtx, abort) as u32);
    a.blr(16);
    a.add_imm_w(COUNT, COUNT, k as u32 + 1);
    a.mov_imm_w(STATUS, 1);
    a.b(exit_flagged); // the flags are the exception's now: not written again
    a.bind(ok);
    true
}

/// One word through the interpreter (`helper`: the context's field for it, exec's or
/// LDM/STM's), with the held registers in the Cpu around it; it stopped or branched: out
/// through `exec_exit`.
fn emit_exec(a: &mut Asm, rc: &mut Regs, w: u32, pc: u32, k: usize, exec_exit: usize, helper: usize) {
    rc.store(a, rc.written);
    store_flags(a);
    a.mov_x(0, CTX);
    a.mov_imm_w(1, w);
    a.mov_imm_w(2, pc);
    a.ldr_x(16, CTX, helper as u32);
    a.blr(16);
    a.mov_w(STATUS, 0);
    load_flags(a);
    let cont = a.label();
    a.cbz_w(STATUS, cont);
    a.add_imm_w(COUNT, COUNT, k as u32 + 1);
    a.b(exec_exit);
    a.bind(cont);
    rc.load(a);
}

/// An LDM or STM: natively when its words are in one page the memory tables have for it (and
/// the address is aligned), otherwise through the interpreter (helper_block, which then fills
/// the table for that page). As exec does it: a stored base is its old value, the written-back
/// base wins over a loaded one. False (nothing emitted) when it isn't translated: the PC in the
/// list, the user-bank and SPSR forms, an empty list, the PC as base.
#[allow(clippy::too_many_arguments)]
fn block_transfer(a: &mut Asm, rc: &mut Regs, w: u32, exec_w: u32, pc: u32, k: usize, exec_exit: usize, privileged: bool) -> bool {
    if (w >> 25) & 7 != 4 {
        return false;
    }
    let list = w & 0xffff;
    let rn = (w >> 16) & 15;
    if list == 0 || list & 0x8000 != 0 || w & 0x0040_0000 != 0 || rn == 15 {
        return false;
    }
    let p = w & 0x0100_0000 != 0;
    let u = w & 0x0080_0000 != 0;
    let wb = w & 0x0020_0000 != 0;
    let load = w & 0x0010_0000 != 0;
    let n = list.count_ones();
    let base = rc.src(a, T0, rn);
    // EA: the lowest address; WB: the base written back
    let lo: i32 = match (p, u) {
        (false, true) => 0,
        (true, true) => 4,
        (false, false) => 4 - 4 * n as i32,
        (true, false) => -4 * n as i32,
    };
    if lo >= 0 {
        a.add_imm_w(EA, base, lo as u32);
    } else {
        a.sub_imm_w(EA, base, (-lo) as u32);
    }
    if wb {
        if u {
            a.add_imm_w(WB, base, 4 * n);
        } else {
            a.sub_imm_w(WB, base, 4 * n);
        }
    }
    // the fast path: aligned, the last word in the first's page, that page in the table
    let slow = a.label();
    let done = a.label();
    a.add_imm_w(F, EA, 4 * n - 4);
    a.logic(2, false, F, F, EA, LSL, 0);
    a.lsr_imm(F, F, 10);
    a.cbnz_w(F, slow);
    a.and3(SCRATCH, EA);
    a.cbnz_w(SCRATCH, slow);
    a.ubfx(F, EA, 10, 10);
    a.ldr_x(F1, CTX, if load { offset_of!(JitCtx, rtlb) } else { offset_of!(JitCtx, wtlb) } as u32);
    a.add_x_lsl(F1, F1, F, 4);
    a.ldr_w(F2, F1, 0);
    a.and_page(SCRATCH, EA);
    a.orr_2_or_3(SCRATCH, SCRATCH, privileged);
    a.logic(2, false, SCRATCH, SCRATCH, F2, LSL, 0);
    a.cbnz_w(SCRATCH, slow);
    a.ldr_x(F1, F1, 8);
    a.add_x_uxtw(F1, F1, EA);
    let mut i = 0;
    for r in 0..15 {
        if list & (1 << r) == 0 {
            continue;
        }
        if load {
            let d = rc.dest(r, T0);
            a.ldr_w(d, F1, 4 * i);
            rc.put(a, d, r);
        } else {
            let s = rc.src(a, T0, r);
            a.str_w(s, F1, 4 * i);
        }
        i += 1;
    }
    if wb {
        rc.put(a, WB, rn);
    }
    a.b(done);
    a.bind(slow);
    emit_exec(a, rc, exec_w, pc, k, exec_exit, offset_of!(JitCtx, block));
    a.bind(done);
    true
}

/// A Thumb halfword's ARM form as exec_thumb makes it, and whether the PC reads word-aligned
/// in it, for the halfwords exec_thumb hands to exec (the same lines as there); None for its
/// own (the high-register ops, BX/BLX, branches, BL, SWI, BKPT, the ARMv6 additions), which the
/// JIT branches itself or leaves to exec_thumb.
fn thumb_arm(it: u32) -> Option<(u32, bool)> {
    let mut instr: u32 = 0xE000_0000;
    let mut special_pc = false;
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
                instr |= 0x059F_0000 | ((it & 0xFF) << 2) | ((it & 0x700) << 4);
                special_pc = true;
            } else if it & 0x0400 != 0 {
                return None;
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
            } else if it & 0x0100 == 0 && (it >> 9) & 7 == 0 {
                instr |= 0x020D_DF00 | (it & 0x7F) | if it & 0x80 != 0 { 0x0040_0000 } else { 0x0080_0000 };
            } else {
                return None;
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
        _ => return None,
    }
    Some((instr, special_pc))
}

/// One Thumb halfword `it` at `pc`: its branches here, its ARM form natively where that is
/// translated, the rest through exec_thumb (helper_exec, Thumb).
#[allow(clippy::too_many_arguments)]
fn thumb_word(a: &mut Asm, rc: &mut Regs, it: u32, pc: u32, k: usize, exit: usize, exec_exit: usize, exit_flagged: usize, privileged: bool, jit: &mut Jit) {
    rc.pcr = pc.wrapping_add(4);
    // a branch: PC = target, out through exit (a conditional one skips over when it fails)
    let branch = |a: &mut Asm, target: u32| {
        a.mov_imm_w(T0, target);
        a.str_w(T0, CPU, regs_off(15));
        a.add_imm_w(COUNT, COUNT, k as u32 + 1);
        a.mov_imm_w(STATUS, 2);
        a.b(exit);
    };
    match it >> 8 {
        0xd0..=0xdd => {
            // B<cond>: the address + 4 + the offset in halfwords
            let skip = a.label();
            a.b_cond(((it >> 8) & 15) ^ 1, skip);
            branch(a, pc.wrapping_add(4).wrapping_add(((it as u8 as i8 as i32) << 1) as u32));
            a.bind(skip);
            jit.native += 1;
            return;
        }
        0xe0..=0xe7 => {
            branch(a, pc.wrapping_add(4).wrapping_add(((((it & 0x7ff) << 21) as i32) >> 20) as u32));
            jit.native += 1;
            return;
        }
        0xf0..=0xf7 => {
            // BL's first half: LR = the address + 2 + the high offset (as exec_thumb)
            let mut off = it & 0x7ff;
            if it & 0x0400 != 0 {
                off |= 0x000F_F800;
            }
            let lr = rc.dest(14, T0);
            a.mov_imm_w(lr, pc.wrapping_add(2).wrapping_add(off << 12));
            rc.put(a, lr, 14);
            jit.native += 1;
            return;
        }
        0xf8..=0xff => {
            // BL's second half: PC = LR + 2 + the low offset, LR = the next halfword | 1
            let l = rc.src(a, T0, 14);
            a.mov_imm_w(T1, 2 + ((it & 0x7ff) << 1));
            a.addsub(0, T2, l, T1, LSL, 0);
            a.str_w(T2, CPU, regs_off(15));
            let lr = rc.dest(14, T0);
            a.mov_imm_w(lr, pc.wrapping_add(2) | 1);
            rc.put(a, lr, 14);
            a.add_imm_w(COUNT, COUNT, k as u32 + 1);
            a.mov_imm_w(STATUS, 2);
            a.b(exit);
            jit.native += 1;
            return;
        }
        _ => {}
    }
    if let Some((w, special_pc)) = thumb_arm(it) {
        if special_pc {
            rc.pcr &= !3;
        }
        if data_processing(a, rc, w) || single_transfer(a, rc, w, pc, k, exit_flagged, privileged) || block_transfer(a, rc, w, it, pc, k, exec_exit, privileged) {
            jit.native += 1;
            return;
        }
    }
    emit_exec(a, rc, it, pc, k, exec_exit, offset_of!(JitCtx, exec));
    jit.interpreted += 1;
}

/// Host code for the block of `words` at `pc0`, run in `privileged` mode: its entry, and the
/// entry a linked block jumps to.
pub fn compile(words: &[u32], pc0: u32, privileged: bool, thumb: bool, jit: &mut Jit) -> Option<(*const u8, *const u8)> {
    let mut a = Asm::new();
    // (Thumb: the registers its halfwords' ARM forms name)
    let arm: Vec<u32> = if thumb { words.iter().map(|&it| thumb_arm(it).map_or(0xF000_0000, |(w, _)| w)).collect() } else { words.to_vec() };
    let mut rc = Regs::choose(&arm, jit.cache_regs);
    // prologue: frame, the callee-saved registers used, the context and CPU
    a.push2(29, 30);
    a.push2(CPU, CTX);
    a.push2(COUNT, STATUS);
    a.push2(FLAGS, EA);
    a.push2(WB, SAVED);
    a.push2(OFF, 28);
    a.mov_x(CTX, 0);
    a.ldr_x(CPU, CTX, offset_of!(JitCtx, regs) as u32);
    a.ldr_x(FLAGS, CTX, offset_of!(JitCtx, flags) as u32);
    a.mov_imm_w(COUNT, 0);
    load_flags(&mut a);
    // a linked block comes in here: the guest's flags in NZCV, COUNT running
    let link_at = a.pos();
    rc.load(&mut a);
    let exit = a.label();
    let exec_exit = a.label();
    let dispatch = a.label();
    let exit_raw = a.label();
    let exit_flagged = a.label();
    for (k, &w) in words.iter().enumerate() {
        if thumb {
            thumb_word(&mut a, &mut rc, w, pc0.wrapping_add(2 * k as u32), k, exit, exec_exit, exit_flagged, privileged, jit);
            continue;
        }
        let pc = pc0.wrapping_add(4 * k as u32);
        rc.pcr = pc.wrapping_add(8);
        let cond = w >> 28;
        let skip = a.label();
        if cond != 14 && cond != 15 {
            a.b_cond(cond ^ 1, skip);
        }
        let mut done = false;
        if cond != 15 && (w >> 25) & 7 == 5 {
            // B, BL
            let off = ((w & 0x00ff_ffff) << 8) as i32 >> 6;
            let target = pc.wrapping_add(8).wrapping_add(off as u32);
            if w & 0x0100_0000 != 0 {
                let lr = rc.dest(14, T0);
                a.mov_imm_w(lr, pc.wrapping_add(4));
                rc.put(&mut a, lr, 14);
            }
            a.mov_imm_w(T0, target);
            a.str_w(T0, CPU, regs_off(15));
            a.add_imm_w(COUNT, COUNT, k as u32 + 1);
            a.mov_imm_w(STATUS, 2);
            a.b(exit);
            done = true;
            jit.native += 1;
        } else if cond != 15 && data_processing(&mut a, &mut rc, w) {
            done = true;
            jit.native += 1;
        } else if cond != 15 && single_transfer(&mut a, &mut rc, w, pc, k, exit_flagged, privileged) {
            done = true;
            jit.native += 1;
        } else if cond != 15 && block_transfer(&mut a, &mut rc, w, w, pc, k, exec_exit, privileged) {
            done = true;
            jit.native += 1;
        }
        if !done {
            // the interpreter, for this one word
            emit_exec(&mut a, &mut rc, w, pc, k, exec_exit, offset_of!(JitCtx, exec));
            jit.interpreted += 1;
        }
        a.bind(skip);
    }
    // the end of the block: the next word's address
    a.mov_imm_w(T0, pc0.wrapping_add(if thumb { 2 } else { 4 } * words.len() as u32));
    a.str_w(T0, CPU, regs_off(15));
    a.add_imm_w(COUNT, COUNT, words.len() as u32);
    a.mov_imm_w(STATUS, 0);
    a.bind(exit);
    rc.store(&mut a, rc.written);
    a.bind(dispatch);
    if jit.link {
        // on to the next block's code when nothing stops it: a helper saw an interrupt to
        // take, less than BLOCK_MAX left of the budget, a misaligned PC, no code for it (no
        // flags touched: the guest's are in NZCV)
        a.ldr_w(F, CTX, offset_of!(JitCtx, nolink) as u32);
        a.cbnz_w(F, exit_raw);
        a.ldr_w(F, CTX, offset_of!(JitCtx, max) as u32);
        a.addsub(2, F, F, COUNT, LSL, 0);
        a.sub_imm_w(F, F, BLOCK_MAX as u32);
        a.tbnz_w(F, 31, exit_raw);
        a.ldr_w(F, CPU, regs_off(15));
        // (Thumb: halfword-aligned, the cache by halfword)
        if thumb {
            a.and1(F1, F);
        } else {
            a.and3(F1, F);
        }
        a.cbnz_w(F1, exit_raw);
        a.ubfx(F1, F, if thumb { 1 } else { 2 }, JC_N.trailing_zeros());
        a.ldr_x(F2, CTX, offset_of!(JitCtx, jcache) as u32);
        a.add_x_lsl(F2, F2, F1, 4);
        a.ldr_w(F1, F2, 0);
        a.logic(2, false, F1, F1, F, LSL, 0);
        a.cbnz_w(F1, exit_raw);
        a.ldr_x(16, F2, 8);
        a.br(16);
    }
    a.bind(exit_raw);
    store_flags(&mut a);
    a.bind(exit_flagged);
    // x0 = count | status << 32
    a.mov_w(0, COUNT);
    a.code.push(0xaa00_8000 | (STATUS << 16)); // orr x0, x0, x22, lsl #32
    a.pop2(OFF, 28);
    a.pop2(WB, SAVED);
    a.pop2(FLAGS, EA);
    a.pop2(COUNT, STATUS);
    a.pop2(CPU, CTX);
    a.pop2(29, 30);
    a.ret();
    // the interpreter stopped the block (1: return) or branched (2: the registers and flags
    // are the Cpu's; link on)
    a.bind(exec_exit);
    a.sub_imm_w(F, STATUS, 1);
    a.cbz_w(F, exit_raw);
    a.b(dispatch);
    let code = a.finish();
    let p = jit.buf.put(&code)?;
    jit.compiled += 1;
    // SAFETY: within the code just put
    Some((p, unsafe { p.add(4 * link_at) }))
}

/// One word through the interpreter, for the code: 0 go on, 1 stop (an event, the mode, Thumb,
/// code_gen or the MMU switch changed), 2 it branched.
pub extern "C" fn helper_exec<B: Bus>(ctx: *mut JitCtx, w: u32, pc: u32) -> u32 {
    // SAFETY: live for the call
    let thumb = unsafe { (*ctx).thumb };
    let size = if thumb { 2 } else { 4 };
    // SAFETY: the context and its pointers are live for the call (run_jit)
    let ctx = unsafe { &mut *ctx };
    let cpu = unsafe { &mut *ctx.cpu };
    let bus = unsafe { &mut *(ctx.bus as *mut B) };
    let (mode, gen) = (cpu.mode, cpu.code_gen);
    cpu.cur_pc = pc;
    cpu.regs[PC] = pc.wrapping_add(size);
    let e = cpu.e;
    let ev = if thumb { cpu.exec_thumb(bus, w, ctx.privileged) } else { cpu.exec(bus, w, false, ctx.privileged, false) };
    // the high-level mode's events wait in pending, as step returns them
    let ev = if cpu.pending != Event::None { std::mem::replace(&mut cpu.pending, Event::None) } else { ev };
    // (the stops run_block's interpreter makes too: the JIT returns where it would; and a
    // change of data endianness, as the memory tables are little-endian only)
    if ev != Event::None || cpu.t != thumb || cpu.mode != mode || cpu.code_gen != gen || cpu.mmu_switch_cy != 0 || cpu.e != e {
        ctx.ev = ev;
        return 1;
    }
    // the memory tables emptied when translation may have changed (domains, the control
    // register, the process ID), and the block goes on; a new process ID empties the jump
    // caches too (they hold PCs, the blocks are kept by fetch address)
    let (mem_gen, pid) = (cpu.mem_gen, cpu.pid);
    if let Some(j) = cpu.jit_mut() {
        j.sync_tlbs(mem_gen);
        if j.pid != pid {
            j.jc_clear();
            j.pid = pid;
        }
    }
    irq_check(ctx, cpu, bus);
    if cpu.regs[PC] != pc.wrapping_add(size) {
        return 2;
    }
    0
}

/// An LDM or STM through the interpreter (its native path missed), then its page put in the
/// memory table when it went to plain memory, for the next time.
pub extern "C" fn helper_block<B: Bus>(ctx: *mut JitCtx, w: u32, pc: u32) -> u32 {
    // SAFETY: live for the call (run_jit)
    let (privileged, cpu) = unsafe { ((*ctx).privileged, &mut *(*ctx).cpu) };
    if unsafe { (*ctx).thumb } {
        // (a Thumb halfword: run, no table fill)
        return helper_exec::<B>(ctx, w, pc);
    }
    let n = (w & 0xffff).count_ones();
    let base = cpu.regs[((w >> 16) & 15) as usize];
    let lo = match (w & 0x0100_0000 != 0, w & 0x0080_0000 != 0) {
        (false, true) => base,
        (true, true) => base.wrapping_add(4),
        (false, false) => base.wrapping_sub(4 * n).wrapping_add(4),
        (true, false) => base.wrapping_sub(4 * n),
    };
    let r = helper_exec::<B>(ctx, w, pc);
    if r != 1 && lo & 3 == 0 {
        let write = w & 0x0010_0000 == 0;
        // SAFETY: live for the call
        let (cpu, bus) = unsafe { (&mut *(*ctx).cpu, &mut *((*ctx).bus as *mut B)) };
        if let Ok(pa) = cpu.translate(bus, lo, 4, write, privileged) {
            fill_tlb(cpu, bus, lo, pa, write, privileged);
        }
    }
    r
}

/// The page of `va` (at `pa`) into the read or write table, when it's plain memory.
fn fill_tlb<B: Bus>(cpu: &mut Cpu, bus: &mut B, va: u32, pa: u32, write: bool, privileged: bool) {
    if let Some((host, writable)) = bus.host_page(pa & !0x3ff) {
        if !write || writable {
            if let Some(j) = cpu.jit_mut() {
                let page = va & !0x3ff;
                let i = ((va >> 10) as usize) & (TLB_N - 1);
                let e = if write { &mut j.wtlb[i] } else { &mut j.rtlb[i] };
                if e.tag == 0 {
                    j.filled.push(i as u16 | if write { 0x8000 } else { 0 });
                }
                let e = if write { &mut j.wtlb[i] } else { &mut j.rtlb[i] };
                e.tag = page | 2 | privileged as u32;
                e.add = (host as u64).wrapping_sub(page as u64);
            }
        }
    }
}

/// After a call out: when the CPU would take an interrupt now, the block must not link on
/// (run_block takes it after the block, as it would between blocks)
fn irq_check<B: Bus>(ctx: &mut JitCtx, cpu: &Cpu, bus: &B) {
    // (the high-level mode has no interrupts)
    if !cpu.hle && ((bus.fiq() && !cpu.f) || (bus.irq() && !cpu.i)) {
        ctx.nolink = 1;
    }
}

/// a helper's answer: the value, or (bit 40) a fault with its status in bits 32-39
fn answer(r: Result<u32, u8>) -> u64 {
    match r {
        Ok(v) => v as u64,
        Err(f) => (1u64 << 40) | ((f as u64) << 32),
    }
}

/// An access for the code's helpers: translated as exec's would be, then read or written
/// through the bus; and, when it was aligned and went to plain memory, the page put in the
/// read or write table for the fast path.
fn access<B: Bus>(ctx: &mut JitCtx, va: u32, size: u32, write: bool, val: u32) -> Result<u32, u8> {
    // SAFETY: live for the call (run_jit)
    let (cpu, bus) = unsafe { (&mut *ctx.cpu, &mut *(ctx.bus as *mut B)) };
    // the page into the table, when the access is aligned, to plain memory, little-endian
    if va & (size - 1) == 0 && !cpu.e {
        if let Ok(pa) = cpu.translate(bus, va, size, write, ctx.privileged) {
            fill_tlb(cpu, bus, va, pa, write, ctx.privileged);
        }
    }
    // the access itself as exec makes it (ARMv5's rotated word, ARMv6's unaligned and
    // big-endian forms)
    let r = if write {
        cpu.store(bus, va, size, val, ctx.privileged).map(|_| 0)
    } else if size == 4 {
        cpu.load_rotated(bus, va, ctx.privileged)
    } else {
        cpu.load(bus, va, size, ctx.privileged)
    };
    irq_check(ctx, cpu, bus);
    r
}

pub extern "C" fn helper_load_word<B: Bus>(ctx: *mut JitCtx, va: u32) -> u64 {
    // SAFETY: live for the call
    let ctx = unsafe { &mut *ctx };
    // as LDR reads a word (access: load_rotated)
    answer(access::<B>(ctx, va, 4, false, 0))
}

pub extern "C" fn helper_load_byte<B: Bus>(ctx: *mut JitCtx, va: u32) -> u64 {
    let ctx = unsafe { &mut *ctx };
    answer(access::<B>(ctx, va, 1, false, 0))
}

pub extern "C" fn helper_store_word<B: Bus>(ctx: *mut JitCtx, va: u32, val: u32) -> u64 {
    let ctx = unsafe { &mut *ctx };
    answer(access::<B>(ctx, va, 4, true, val))
}

pub extern "C" fn helper_store_byte<B: Bus>(ctx: *mut JitCtx, va: u32, val: u32) -> u64 {
    let ctx = unsafe { &mut *ctx };
    answer(access::<B>(ctx, va, 1, true, val & 0xff))
}

/// a transfer's fault: the data abort, as exec takes it (the PC and flags set first)
pub extern "C" fn helper_abort(ctx: *mut JitCtx, va: u32, fsr: u32, pc: u32) {
    let ctx = unsafe { &mut *ctx };
    let cpu = unsafe { &mut *ctx.cpu };
    cpu.cur_pc = pc;
    cpu.regs[PC] = pc.wrapping_add(if ctx.thumb { 2 } else { 4 });
    cpu.mem_err(va, false, fsr as u8);
}

impl Cpu {
    /// Use the JIT (and with it the block cache), where the host is aarch64.
    pub fn enable_jit(&mut self) {
        // the XScale, or the ARM1136 under a high-level kernel (the E72)
        if !matches!((self.arch, self.hle), (Arch::V5te, false) | (Arch::V6, true)) {
            return;
        }
        if self.blocks.is_none() {
            self.blocks = Some(Box::new(super::block::Blocks::with_entries(super::block::JIT_ENTRIES)));
        }
        if let Some(b) = self.blocks.as_mut() {
            b.jit = Jit::new().map(Box::new);
        }
    }

    /// the JIT, in the block cache this CPU holds
    pub(super) fn jit_mut(&mut self) -> Option<&mut Jit> {
        self.blocks.as_mut()?.jit.as_deref_mut()
    }

    /// times the JIT's code buffer was thrown away (filled: compiled minus built is about the
    /// recompiles after it; JIT_BUF_MB sizes it)
    pub fn jit_resets(&self) -> Option<u64> {
        self.blocks.as_ref()?.jit.as_ref().map(|j| j.resets)
    }

    /// (blocks compiled, instructions translated natively, through exec)
    pub fn jit_stats(&self) -> Option<(u64, u64, u64)> {
        self.blocks.as_ref()?.jit.as_ref().map(|j| (j.compiled, j.native, j.interpreted))
    }

    /// Run compiled code at `code` for the block about to run: (instructions, event, whether
    /// the next block may follow).
    pub(super) fn run_jit<B: Bus>(&mut self, bus: &mut B, code: *const u8, privileged: bool, thumb: bool, max: u32) -> (u32, Event, bool) {
        let jc = privileged as usize + 2 * thumb as usize;
        let mem_gen = self.mem_gen;
        let big = self.e;
        let (rtlb, wtlb, jcache) = match self.jit_mut() {
            Some(j) => {
                j.sync_tlbs(mem_gen);
                if big {
                    // big-endian data: no direct accesses (empty tables, every access a miss)
                    (j.none.as_mut_ptr(), j.none.as_mut_ptr(), j.jc[jc].as_mut_ptr())
                } else {
                    (j.rtlb.as_mut_ptr(), j.wtlb.as_mut_ptr(), j.jc[jc].as_mut_ptr())
                }
            }
            None => return (0, Event::None, false),
        };
        let me = self as *mut Cpu;
        // SAFETY: field addresses within this Cpu
        let (regs, flags) = unsafe { ((*me).regs.as_mut_ptr(), (me as *mut u8).add(flags_base())) };
        let mut ctx = JitCtx {
            cpu: me,
            bus: bus as *mut B as *mut u8,
            exec: helper_exec::<B> as *const () as usize,
            regs,
            flags,
            load_word: helper_load_word::<B> as *const () as usize,
            load_byte: helper_load_byte::<B> as *const () as usize,
            store_word: helper_store_word::<B> as *const () as usize,
            store_byte: helper_store_byte::<B> as *const () as usize,
            abort: helper_abort as *const () as usize,
            block: helper_block::<B> as *const () as usize,
            rtlb,
            wtlb,
            jcache,
            max,
            nolink: 0,
            privileged,
            thumb,
            ev: Event::None,
        };
        // SAFETY: code made by compile for this CPU type; it only touches the Cpu through the
        // context, and calls back through helper_exec
        let f: extern "C" fn(*mut JitCtx) -> u64 = unsafe { std::mem::transmute(code) };
        let r = f(&mut ctx);
        let (n, status) = (r as u32, (r >> 32) as u32);
        // a fault in the high-level mode is left pending (helper_abort), as step returns it
        let ev = if self.pending != Event::None { std::mem::replace(&mut self.pending, Event::None) } else { ctx.ev };
        (n, ev, status != 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// flat memory: code at CODE, data at DATA, a device page at DEV (no fast path) whose
    /// first 64 bytes raise the interrupt line while one of their low bits is set
    #[derive(Clone)]
    struct Ram(Vec<u8>);
    const CODE: u32 = 0x1000;
    const DATA: u32 = 0x8000;
    const DEV: u32 = 0xc000;


    impl Bus for Ram {
        fn read(&mut self, pa: u32, size: u32) -> Option<u32> {
            let a = pa as usize;
            if a + size as usize > self.0.len() {
                return None;
            }
            let mut v = 0u32;
            for i in 0..size as usize {
                v |= (self.0[a + i] as u32) << (8 * i);
            }
            Some(v)
        }
        fn write(&mut self, pa: u32, size: u32, val: u32) -> bool {
            let a = pa as usize;
            if a + size as usize > self.0.len() {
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
            self.0[DEV as usize..DEV as usize + 64].iter().any(|b| b & 1 != 0)
        }
        fn fiq(&self) -> bool {
            false
        }
        fn host_page(&mut self, pa: u32) -> Option<(*mut u8, bool)> {
            // the code's pages read-only (as a ROM), the rest read-write
            let a = pa as usize;
            (a + 1024 <= self.0.len() && pa & !0x3ff != DEV).then(|| (unsafe { self.0.as_mut_ptr().add(a) }, pa >= 0x4000))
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

    /// a random instruction that doesn't end a block: data processing of every form (the ones
    /// translated and the ones left to exec), loads and stores off r12, multiplies, CLZ
    fn random_word(r: &mut Rng) -> u32 {
        let cond = if r.below(3) == 0 { r.below(15) } else { 14 };
        let reg = |r: &mut Rng| r.below(15); // r0-r14 (r15 only as a source, below)
        match r.below(10) {
            0..=6 => {
                let op = r.below(16);
                let s = if (8..=11).contains(&op) { 1 } else { r.below(2) };
                let rn = if r.below(12) == 0 { 15 } else { reg(r) };
                let rd = reg(r);
                let op2 = if r.below(2) == 0 {
                    0x0200_0000 | (r.below(16) << 8) | r.below(256)
                } else if r.below(6) == 0 {
                    // a register shifted by a register
                    (r.below(14) << 8) | (r.below(4) << 5) | 0x10 | reg(r)
                } else {
                    let rm = if r.below(12) == 0 { 15 } else { reg(r) };
                    (r.below(32) << 7) | (r.below(4) << 5) | rm
                };
                (cond << 28) | (op << 21) | (s << 20) | (rn << 16) | (rd << 12) | op2
            }
            7 => {
                // LDR/STR/LDRB/STRB off r12 (sometimes r11 or the PC): an immediate or a
                // shifted register offset, up or down, pre- or post-indexed, with writeback
                // (which can walk the base out of memory: faults); rd may be the base
                let rd = if r.below(8) == 0 { 12 } else { reg(r) };
                let rn = match r.below(10) {
                    0 => 15,
                    1 => 11,
                    2 => 10,
                    _ => 12,
                };
                let (l, b, p, u, wb) = (r.below(2), r.below(2), r.below(4).min(1), r.below(2), r.below(3) / 2);
                let off = if r.below(3) == 0 {
                    let rm = if r.below(10) == 0 { 15 } else { reg(r) };
                    0x0200_0000 | (r.below(32) << 7) | (r.below(4) << 5) | rm
                } else {
                    r.below(64) * if b == 1 { 1 } else { 4 }
                };
                (cond << 28) | 0x0400_0000 | (p << 24) | (u << 23) | (b << 22) | (wb << 21) | (l << 20) | (rn << 16) | (rd << 12) | off
            }
            8 if r.below(2) == 0 => {
                // LDM/STM (no PC, no user-bank form) off r12, r11 or r10 (the device page), every
                // addressing mode, with writeback now and then; the base may be in the list
                let rn = [12, 12, 11, 10][r.below(4) as usize];
                let list = (r.next() & 0x7fff) & if r.below(2) == 0 { 0x00f0 | (1 << rn) } else { 0x7fff };
                let list = if list == 0 { 1 << r.below(15) } else { list };
                (cond << 28) | 0x0800_0000 | (r.below(4) << 23) | (r.below(2) << 21) | (r.below(2) << 20) | (rn << 16) | list
            }
            8 => {
                // MUL/MLA
                let rd = r.below(12);
                (cond << 28) | (r.below(2) << 21) | (r.below(2) << 20) | (rd << 16) | (r.below(12) << 12) | (r.below(12) << 8) | 0x90 | r.below(12)
            }
            _ => {
                // CLZ
                (cond << 28) | 0x016f_0f10 | (reg(r) << 12) | reg(r)
            }
        }
    }

    fn setup(r: &mut Rng, words: &[u32]) -> (Cpu, Ram) {
        let mut ram = Ram(vec![0; 0x10000]);
        for (i, w) in words.iter().enumerate() {
            ram.write(CODE + 4 * i as u32, 4, *w);
        }
        for a in (DATA..DATA + 0x400).step_by(4) {
            let v = r.next();
            ram.write(a, 4, v);
        }
        let mut cpu = Cpu::new(CODE, 0x6905_4117, 0);
        for i in 0..15 {
            cpu.regs[i] = r.next();
        }
        cpu.regs[12] = DATA;
        cpu.regs[11] = DATA + 0x200 + (r.below(64) & !3);
        cpu.regs[10] = DEV + 4 * r.below(8);
        cpu.regs[PC] = CODE;
        // supervisor mode, FIQs off, IRQs on now and then, random flags
        cpu.set_cpsr(0x13 | 0x40 | if r.below(3) == 0 { 0 } else { 0x80 } | (r.below(16) << 28));
        (cpu, ram)
    }

    /// The JIT against the block cache's interpreter, block by block, on random code.
    #[test]
    fn jit_matches_interpreter() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let mut native = 0;
        // blocks dispatched by run_block (the JIT's fewer: linked), runs ended in an IRQ
        let (mut runs_a, mut runs_b, mut irqs) = (0, 0, 0);
        let cases = std::env::var("JIT_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(20000);
        for case in 0..cases {
            let n = 1 + r.below(15) as usize;
            let mut words: Vec<u32> = (0..n).map(|_| random_word(&mut r)).collect();
            // end with a branch now and then (B or BL, maybe conditional), a few words on
            if r.below(3) == 0 {
                let cond = if r.below(2) == 0 { r.below(15) } else { 14 };
                words.push((cond << 28) | 0x0a00_0000 | (r.below(2) << 24) | r.below(8));
            }
            // or loops: blocks ending in branches back to the start or to each other (B, or a
            // conditional one), run on until the budget ends
            let max = if r.below(2) == 0 {
                for _ in 0..1 + r.below(3) {
                    for _ in 0..1 + r.below(12) {
                        words.push(random_word(&mut r));
                    }
                    let to = r.below(words.len() as u32);
                    let off = (to as i32 - words.len() as i32 - 2) as u32 & 0x00ff_ffff;
                    let cond = if r.below(2) == 0 { r.below(15) } else { 14 };
                    words.push((cond << 28) | 0x0a00_0000 | off);
                }
                [64, 300, 1000][r.below(3) as usize]
            } else {
                64
            };
            let seed = r.0;
            let (mut a, mut ram_a) = setup(&mut Rng(seed), &words);
            let (mut b, mut ram_b) = setup(&mut Rng(seed), &words);
            a.enable_blocks();
            b.enable_jit();
            let (na, ea) = a.run_block(&mut ram_a, max);
            let (nb, eb) = b.run_block(&mut ram_b, max);
            native = b.jit_stats().unwrap().1;
            runs_a += a.block_stats().unwrap().1;
            runs_b += b.block_stats().unwrap().1;
            // (a run stops at an interrupt to take; the next takes it)
            irqs += (ram_a.irq() && a.cpsr() & 0x80 == 0) as u32;
            let show = || words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ");
            assert_eq!((na, ea), (nb, eb), "case {case}: count/event; words {}", show());
            assert_eq!(a.regs, b.regs, "case {case}: registers; words {}; count {na}, ev {ea:?}, cpsr {:08x} / {:08x}", show(), a.cpsr(), b.cpsr());
            assert_eq!(a.cpsr(), b.cpsr(), "case {case}: cpsr; words {}", show());
            assert!(ram_a.0 == ram_b.0, "case {case}: memory; words {}", show());
            // again from the top, the JIT's memory tables filled now (when nothing ended the
            // first run in an exception)
            if a.cpsr() & 0x1f == 0x13 {
                a.regs[PC] = CODE;
                b.regs[PC] = CODE;
                let (na, ea) = a.run_block(&mut ram_a, max);
                let (nb, eb) = b.run_block(&mut ram_b, max);
                assert_eq!((na, ea), (nb, eb), "case {case} again: count/event; words {}", show());
                assert_eq!(a.regs, b.regs, "case {case} again: registers; words {}", show());
                assert_eq!(a.cpsr(), b.cpsr(), "case {case} again: cpsr; words {}", show());
                assert!(ram_a.0 == ram_b.0, "case {case} again: memory; words {}", show());
            }
        }
        assert!(native > 0);
        eprintln!("blocks dispatched: interpreter {runs_a}, JIT {runs_b}; {irqs} runs stopped for an IRQ");
        if env_on("JIT_LINK") {
            assert!(runs_b < runs_a * 3 / 4, "linking: {runs_b} of {runs_a}");
        }
        assert!(irqs > 0);
    }
}
