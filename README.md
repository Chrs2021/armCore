# arm-core

The ARM CPU shared by two emulators:

* **palm-emu** ([palmCentroEmu](https://github.com/Chrs2021/palmCentroEmu)): the Palm Treo's XScale, ARMv5TE, full system: MMU,
  instruction cache, cp15, exceptions and interrupts (`Cpu::new`).
* **e72-emu**: the Nokia E72's ARM1136JF-S, ARMv6 with VFPv2, in user
  mode under a high-level kernel (`Cpu::new_arm1136_user`): a SWI, a fault or an undefined
  instruction stops the step as an `Event` (`Swi(n)`, `Fault`, `Undefined`) instead of taking an
  exception vector, and fetches bypass the instruction cache.

A Rust port of Dmitry Grinberg's uARM CPU (GPL v3), moved here from palm-emu on 2026-11-30;
palm-emu re-exports it as `crate::cpu`, `crate::mmu`, `crate::icache` and `crate::Bus`. Both
projects depend on it by path (`../../armCore`): keep the folders side by side when copying them
(for example into the build VM).

## What's in it

| file | what |
| --- | --- |
| `src/cpu.rs` | the core: ARM and Thumb (Thumb decoded into ARM), banked modes, exceptions, cp15, the ARMv5TE instruction set |
| `src/mmu.rs`, `src/icache.rs` | the XScale MMU (uARM's TLB shape, with a 256-entry micro-TLB in front of it outside uARM compat mode) and instruction cache |
| `src/cpu/block.rs` | an opt-in block cache for the XScale (`enable_blocks`, `run_block`): runs of ARM words fetched once through the instruction cache, run back to back and chained across branches; dropped as the instruction cache would drop them (a line's invalidate takes the blocks over it; a full invalidate, TLB flush, new page table, MMU switch or reset takes all). palm-emu uses it. Also in the high-level ARMv6 mode (the E72): Thumb blocks of halfwords, fetched through the bus, events (SWI, fault, undefined) ending a block where `step` returns them, VFP kept inside blocks; `code_changed(va, len)` drops the blocks over code that a loader or an IMB changed; one cache can be shared by CPUs that see the same code (`take_blocks`/`put_blocks`, `Blocks::code_changed`), and the high-level mode never clears it for a CPU's own reasons; Thumb blocks only in that mode for now (palm-emu's XScale runs Thumb by `step`, as before) (`cargo test hle_blocks`: random ARM/Thumb code through `step` and `run_block`, the same state after every run) |
| `src/cpu/jit.rs`, `src/jit_asm.rs` | an opt-in JIT over the block cache on aarch64 hosts (`enable_jit`, callable on every host and a no-op without aarch64: the XScale, or the ARM1136 in hle mode, the E72, Thumb included: its halfwords through their ARM forms, its branches and BL natively; it lives in the block cache, so a shared cache shares it): each block's ARM words become host code (data processing, B/BL, LDR/STR/LDRB/STRB and LDM/STM natively, the rest through `exec`), guest flags in the host's NZCV, the most-used registers held in host registers, loads and stores straight to host memory through its own page tables (`Bus::host_page`), blocks linked through a jump cache unless a helper saw an interrupt to take. Checked against the interpreter by a random differential test (`cargo test jit`, `JIT_CASES=300000` for more) and by palm-emu's `PALM_STATE_EVERY` |
| `src/cpu/v6.rs` | ARMv6, used only when `arch == Arch::V6`: the media instructions (parallel add and subtract with GE, SEL, PKH, SSAT/USAT and the 16-bit forms, the extends, REV forms, USAD8, the dual and most-significant-word multiplies), UMAAL, LDREX/STREX with the ARMv6K B/H/D forms and CLREX, CPS, SETEND, the Thumb ARMv6 forms, unaligned word and halfword access, the user-mode cp15 registers (c13 thread IDs, c7 barriers) |
| `src/cpu/vfp.rs` | VFPv2 (cp10/11), `Arch::V6` only: transfers, loads, stores and multiples, the arithmetic (multiply-accumulates as separate rounded steps), compares, conversions with the rounding modes, flush-to-zero and default NaN |
| `src/bin/arm-trace.rs` | runs a flat binary as an ARM1136 in user mode with a per-instruction trace |
| `tools/uc-trace.c` | the same trace from Unicorn's ARM1136 (QEMU's model) |
| `tools/v6-fuzz.py` | random ARMv6 (and `--vfp`) programs through both, compared line by line |

An XScale (`Arch::V5te`, `hle` off) runs exactly the code it ran before ARMv6 was added: every
new path is behind the architecture or the high-level flag.

## How it was checked

* **ARMv5TE against uARM** (palm-emu's `tools/cpu-fuzz.py`), after the move and again after
  ARMv6 was added: 30 seeds of 4,000 random instructions, 10 with the MMU and cache on, about
  3.4 M traced steps: **all identical**. Palm's smoke ROM draws the same screen at the same
  speed (about 60 M instructions a second on the Mac).
* **ARMv6 and VFPv2 against Unicorn 2.1.4's ARM1136** (`tools/v6-fuzz.py`): random user-mode
  programs mixing ARMv5 data processing, multiplies, DSP ops, loads and stores (unaligned ones
  included), block transfers and branches with every ARMv6 instruction above, exclusives (with
  and without CLREX or a moved address), and Thumb blocks with the ARMv6 Thumb forms; with
  `--vfp`, VFP arithmetic, multiply-accumulates, compares with FMSTAT, conversions (with the
  rounding modes), transfers, loads, stores and multiples, from registers seeded with NaNs,
  infinities, denormals and zeros, under random flush-to-zero and default-NaN settings.
  40 integer seeds and 40 VFP seeds of 3,000 instructions (about 1.6 M traced lines): **all
  identical.** A planted fault (REV off by one bit) is caught.

Not modelled, and so left out of the comparison: FPSCR's cumulative exception flags (IOC, DZC,
OFC, UFC, IXC, IDC; the fuzz reads FPSCR only into `lr` and masks those bits there), VFP short
vectors (FPSCR LEN > 0; nothing built for the EABI uses them), and the exclusive monitor's
value check (QEMU's STREX also fails when the word changed; this one checks the address only,
as the ARM1136's local monitor does).

## Build and test

```sh
cargo build --release                                   # the library and arm-trace
clang -O2 -I/opt/homebrew/include -o build/uc-trace tools/uc-trace.c -L/opt/homebrew/lib -lunicorn
python3 tools/v6-fuzz.py --seed 1 --count 3000          # integer
python3 tools/v6-fuzz.py --seed 1 --count 3000 --vfp    # with VFP
```

Needs Homebrew's `llvm` (to assemble ARMv6) and `unicorn`.
