#!/usr/bin/env python3
"""Compare arm-core's ARM1136 (ARMv6 + VFPv2, user mode) against Unicorn's on random programs.

Generates a random user-mode program: ARMv5 data processing, multiplies, DSP ops, loads and
stores (word and halfword ones unaligned too), block transfers and branches; the ARMv6 media
instructions, UMAAL, exclusives, CPS and Thumb blocks with the ARMv6 Thumb forms; and, with
--vfp, VFPv2 arithmetic, compares, conversions, transfers, loads, stores and multiples under
random FZ/DN settings (FPSCR's cumulative exception flags are not modelled and are ignored). Assembles it with LLVM, runs it in arm-trace (arm-core) and uc-trace
(Unicorn), and reports the first line where the traces differ.

    tools/v6-fuzz.py [--seed N] [--count N] [--vfp] [--keep]

Build first: cargo build --release (arm-trace); clang ... tools/uc-trace.c (see README).
"""

import argparse
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "build", "fuzz")
RUST = os.path.join(ROOT, "target", "release", "arm-trace")
UC = os.path.join(ROOT, "build", "uc-trace")
LLVM = subprocess.run(["brew", "--prefix", "llvm"], capture_output=True, text=True).stdout.strip()

CONDS = ["eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"]
DST = [f"r{i}" for i in range(11)]          # r11 scratch, r12 data base, r13 stack
SRC = [f"r{i}" for i in range(13)]
DATA = 0x100000
STACK = 0x180000


def imm_operand(r):
    v = r.getrandbits(8)
    rot = r.randrange(16) * 2
    val = ((v >> rot) | (v << (32 - rot))) & 0xFFFFFFFF if rot else v
    return f"#{val}"


def operand2(r):
    k = r.randrange(5)
    rm = r.choice(SRC)
    if k == 0:
        return imm_operand(r)
    if k == 1:
        return rm
    if k == 2:
        return f"{rm}, {r.choice(['lsl', 'lsr', 'asr', 'ror'])} #{r.randrange(1, 32)}"
    if k == 3:
        return f"{rm}, rrx"
    return f"{rm}, {r.choice(['lsl', 'lsr', 'asr', 'ror'])} {r.choice(DST)}"


def cond(r, p=0.3):
    return r.choice(CONDS) if r.random() < p else ""


def arm_dp(r):
    op = r.choice(["and", "eor", "sub", "rsb", "add", "adc", "sbc", "rsc", "orr", "mov", "bic", "mvn", "tst", "teq", "cmp", "cmn"])
    c = cond(r)
    if op in ("tst", "teq", "cmp", "cmn"):
        return f"{op}{c} {r.choice(SRC)}, {operand2(r)}"
    s = "s" if r.random() < 0.5 else ""
    if op in ("mov", "mvn"):
        return f"{op}{s}{c} {r.choice(DST)}, {operand2(r)}"
    return f"{op}{s}{c} {r.choice(DST)}, {r.choice(SRC)}, {operand2(r)}"


def distinct(r, n):
    return r.sample(DST, n)


def arm_mul(r):
    c = cond(r)
    s = "s" if r.random() < 0.5 else ""
    k = r.randrange(6)
    a, b, d, e = distinct(r, 4)
    if k == 0:
        return f"mul{s}{c} {a}, {b}, {d}"
    if k == 1:
        return f"mla{s}{c} {a}, {b}, {d}, {e}"
    return f"{['umull', 'umlal', 'smull', 'smlal'][k - 2]}{s}{c} {a}, {b}, {d}, {e}"


def arm_dsp(r):
    a, b, d, e = distinct(r, 4)
    k = r.randrange(7)
    xy = r.choice(["bb", "bt", "tb", "tt"])
    return [
        f"smla{xy} {a}, {b}, {d}, {e}", f"smul{xy} {a}, {b}, {d}", f"smlaw{xy[1]} {a}, {b}, {d}, {e}",
        f"smulw{xy[1]} {a}, {b}, {d}", f"smlal{xy} {a}, {b}, {d}, {e}",
        f"{r.choice(['qadd', 'qsub', 'qdadd', 'qdsub'])} {a}, {b}, {d}", f"clz {a}, {b}",
    ][k]


def arm_mem(r):
    k = r.randrange(9)
    c = cond(r, 0.2)
    rd = r.choice(DST)
    sign = r.choice(["", "-"])
    if k in (0, 1):
        off = r.randrange(0, 256, 4) if r.random() < 0.7 else r.randrange(256)   # unaligned too
        return f"{r.choice(['ldr', 'str'])}{c} {rd}, [r12, #{sign}{off}]"
    if k == 2:
        return f"{r.choice(['ldrb', 'strb'])}{c} {rd}, [r12, #{sign}{r.randrange(256)}]"
    if k in (3, 4):
        off = r.randrange(0, 256, 2) if r.random() < 0.7 else r.randrange(256)
        return f"{r.choice(['ldrh', 'strh', 'ldrsh'])}{c} {rd}, [r12, #{sign}{off}]"
    if k == 5:
        return f"ldrsb{c} {rd}, [r12, #{sign}{r.randrange(256)}]"
    if k == 6:
        base = r.choice([0, 2, 4, 6, 8])
        return f"{r.choice(['ldrd', 'strd'])}{c} r{base}, r{base + 1}, [r12, #{sign}{r.randrange(0, 256, 8)}]"
    if k == 7:
        regs = sorted(r.sample(range(11), r.randrange(1, 6)))
        lst = ", ".join(f"r{x}" for x in regs)
        return f"{r.choice(['ldm', 'stm'])}{r.choice(['ia', 'ib', 'da', 'db'])}{c} r12, {{{lst}}}"
    a, b = distinct(r, 2)
    return f"{r.choice(['swp', 'swpb'])}{c} {a}, {b}, [r12]"


def arm_v6(r):
    a, b, d, e = distinct(r, 4)
    k = r.randrange(16)
    c = cond(r, 0.2)
    if k in (0, 1):
        pfx = r.choice(["s", "q", "sh", "u", "uq", "uh"])
        op = r.choice(["add16", "asx", "sax", "sub16", "add8", "sub8"])
        return f"{pfx}{op}{c} {a}, {r.choice(SRC[:11])}, {r.choice(SRC[:11])}"
    if k == 2:
        return f"sel{c} {a}, {b}, {d}"
    if k == 3:
        return r.choice([f"pkhbt{c} {a}, {b}, {d}, lsl #{r.randrange(32)}", f"pkhtb{c} {a}, {b}, {d}, asr #{r.randrange(1, 33)}"])
    if k == 4:
        sh = r.choice(["", f", lsl #{r.randrange(1, 32)}", f", asr #{r.randrange(1, 33)}"])
        return r.choice([f"ssat{c} {a}, #{r.randrange(1, 33)}, {b}{sh}", f"usat{c} {a}, #{r.randrange(32)}, {b}{sh}"])
    if k == 5:
        return r.choice([f"ssat16{c} {a}, #{r.randrange(1, 17)}, {b}", f"usat16{c} {a}, #{r.randrange(16)}, {b}"])
    if k == 6:
        op = r.choice(["sxtab", "sxtah", "sxtab16", "uxtab", "uxtah", "uxtab16"])
        return f"{op}{c} {a}, {b}, {d}, ror #{r.choice([0, 8, 16, 24])}"
    if k == 7:
        op = r.choice(["sxtb", "sxth", "sxtb16", "uxtb", "uxth", "uxtb16"])
        return f"{op}{c} {a}, {b}, ror #{r.choice([0, 8, 16, 24])}"
    if k == 8:
        return f"{r.choice(['rev', 'rev16', 'revsh'])}{c} {a}, {b}"
    if k == 9:
        return r.choice([f"usad8{c} {a}, {b}, {d}", f"usada8{c} {a}, {b}, {d}, {e}"])
    if k == 10:
        x = r.choice(["", "x"])
        return r.choice([f"smlad{x}{c} {a}, {b}, {d}, {e}", f"smlsd{x}{c} {a}, {b}, {d}, {e}",
                         f"smuad{x}{c} {a}, {b}, {d}", f"smusd{x}{c} {a}, {b}, {d}"])
    if k == 11:
        x = r.choice(["", "x"])
        return f"{r.choice(['smlald', 'smlsld'])}{x}{c} {a}, {b}, {d}, {e}"
    if k == 12:
        rr = r.choice(["", "r"])
        return r.choice([f"smmla{rr}{c} {a}, {b}, {d}, {e}", f"smmls{rr}{c} {a}, {b}, {d}, {e}", f"smmul{rr}{c} {a}, {b}, {d}"])
    if k == 13:
        return f"umaal{c} {a}, {b}, {d}, {e}"
    if k == 14:
        return r.choice(["cpsie i", "cpsid f", "clrex", "mrs " + a + ", apsr"])
    return arm_dp(r)


def exclusive(r):
    """LDREX..STREX on the data area, sometimes broken by CLREX or a different address."""
    off = r.randrange(0, 64, 8)
    a, b = distinct(r, 2)
    size = r.choice(["", "b", "h", "d"])
    L = [f"add r11, r12, #{off}"]
    if size == "d":
        L.append("ldrexd r0, r1, [r11]")
    else:
        L.append(f"ldrex{size} {a}, [r11]")
    for _ in range(r.randrange(3)):
        L.append(arm_dp(r))
    if r.random() < 0.15:
        L.append("clrex")
    if r.random() < 0.15:
        L.append("add r11, r11, #8")
    if size == "d":
        st = r.choice(["r6", "r8", "r10"])
        L.append(f"strexd {st}, r2, r3, [r11]")
    else:
        L.append(f"strex{size} {b}, {r.choice([x for x in DST if x != b])}, [r11]")
    return L


THUMB_LO = [f"r{i}" for i in range(7)]       # r7 is the Thumb data base


def thumb_instr(r):
    k = r.randrange(14)
    a, b = r.choice(THUMB_LO), r.choice(THUMB_LO + ["r7"])
    if k == 0:
        return f"{r.choice(['lsls', 'lsrs', 'asrs'])} {a}, {b}, #{r.randrange(1, 32)}"
    if k == 1:
        return f"{r.choice(['adds', 'subs'])} {a}, {b}, {r.choice(THUMB_LO)}"
    if k == 2:
        return f"{r.choice(['adds', 'subs'])} {a}, {b}, #{r.randrange(8)}"
    if k == 3:
        return f"{r.choice(['movs', 'cmp', 'adds', 'subs'])} {a}, #{r.randrange(256)}"
    if k in (4, 5):
        op = r.choice(["ands", "eors", "lsls", "lsrs", "asrs", "adcs", "sbcs", "rors", "tst", "cmp", "cmn", "orrs", "bics", "mvns"])
        return f"{op} {a}, {b}"
    if k == 6:
        hi = r.choice(["r8", "r9", "r10"])
        return r.choice([f"mov {hi}, {a}", f"mov {a}, {hi}", f"add {a}, {hi}", f"cmp {a}, {hi}", f"mov {a}, {b}"])
    if k in (7, 8):
        op, al = r.choice([("ldr", 4), ("str", 4), ("ldrh", 2), ("strh", 2), ("ldrb", 1), ("strb", 1)])
        return f"{op} {a}, [r7, #{r.randrange(32) * al}]"
    if k == 9:
        return f"add {a}, sp, #{r.randrange(0, 1024, 4)}"
    if k in (10, 11):
        return f"{r.choice(['sxth', 'sxtb', 'uxth', 'uxtb', 'rev', 'rev16', 'revsh'])} {a}, {b}"
    if k == 12:
        return r.choice(["cpsie i", "cpsid f"])
    return f"{r.choice(['ldr', 'str'])} {a}, [sp, #{r.randrange(0, 1024, 4)}]"


def thumb_block(r, n):
    lines = ["mov r7, r12", "add r11, pc, #1", "bx r11", ".thumb"]
    i = 0
    while i < n:
        if r.random() < 0.12:
            lab = f".Lt{r.getrandbits(40):x}"
            lines.append(f"b{r.choice(CONDS)} {lab}")
            for _ in range(r.randrange(0, 3)):
                lines.append(thumb_instr(r))
                i += 1
            lines.append(f"{lab}:")
        else:
            lines.append(thumb_instr(r))
            i += 1
    lines += [".balign 4", "bx pc", "nop", ".arm"]
    return lines


# --- VFP ---

def sreg(r):
    return f"s{r.randrange(32)}"


def dreg(r):
    return f"d{r.randrange(16)}"


def vfp_instr(r):
    k = r.randrange(14)
    c = cond(r, 0.15)
    dbl = r.random() < 0.4
    t, R = ("f64", dreg) if dbl else ("f32", sreg)
    if k in (0, 1, 2):
        op = r.choice(["vadd", "vsub", "vmul", "vnmul", "vdiv"])
        return f"{op}{c}.{t} {R(r)}, {R(r)}, {R(r)}"
    if k in (3, 4):
        op = r.choice(["vmla", "vmls", "vnmla", "vnmls"])
        return f"{op}{c}.{t} {R(r)}, {R(r)}, {R(r)}"
    if k == 5:
        return f"{r.choice(['vmov', 'vabs', 'vneg', 'vsqrt'])}{c}.{t} {R(r)}, {R(r)}"
    if k == 6:
        z = r.random() < 0.3
        return [f"{r.choice(['vcmp', 'vcmpe'])}{c}.{t} {R(r)}, {'#0' if z else R(r)}", "vmrs APSR_nzcv, fpscr"]
    if k == 7:
        return r.choice([f"vcvt{c}.f64.f32 {dreg(r)}, {sreg(r)}", f"vcvt{c}.f32.f64 {sreg(r)}, {dreg(r)}"])
    if k == 8:
        return f"vcvt{c}.{t}.{r.choice(['s32', 'u32'])} {R(r)}, {sreg(r)}"
    if k == 9:
        src = dreg(r) if dbl else sreg(r)
        if r.random() < 0.5:
            return f"vcvt{c}.{r.choice(['s32', 'u32'])}.{t} {sreg(r)}, {src}"
        # FTOSI/FTOUI honour the rounding mode: set one around it, then back to nearest
        rm = r.randrange(4) << 22
        return ["vmrs lr, fpscr", "bic lr, lr, #0xC00000", f"orr lr, lr, #{rm}", "vmsr fpscr, lr",
                f"vcvtr.{r.choice(['s32', 'u32'])}.{t} {sreg(r)}, {src}",
                "vmrs lr, fpscr", "bic lr, lr, #0xC00000", "vmsr fpscr, lr"]
    if k == 10:
        a, b = distinct(r, 2)
        return r.choice([f"vmov{c} {sreg(r)}, {a}", f"vmov{c} {a}, {sreg(r)}", f"vmov{c} {dreg(r)}, {a}, {b}",
                         f"vmov{c} {a}, {b}, {dreg(r)}"])
    if k == 11:
        off = r.randrange(0, 256, 4)
        return r.choice([f"vldr{c} {sreg(r)}, [r12, #{off}]", f"vstr{c} {sreg(r)}, [r12, #{off}]",
                         f"vldr{c} {dreg(r)}, [r12, #{off}]", f"vstr{c} {dreg(r)}, [r12, #{off}]"])
    if k == 12:
        if r.random() < 0.5:
            s = r.randrange(32)
            n = r.randrange(1, min(8, 32 - s) + 1)
            lst = f"s{s}-s{s + n - 1}" if n > 1 else f"s{s}"
        else:
            s = r.randrange(16)
            n = r.randrange(1, min(4, 16 - s) + 1)
            lst = f"d{s}-d{s + n - 1}" if n > 1 else f"d{s}"
        return r.choice([f"vldmia r12, {{{lst}}}", f"vstmia r12, {{{lst}}}",
                         ["add r11, r12, #128", f"vldmdb r11!, {{{lst}}}"], ["add r11, r12, #128", f"vstmia r11!, {{{lst}}}"]])
    return "vmrs lr, fpscr"


SPECIAL = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FA00000, 0xFFC12345, 0x00000001,
           0x807FFFFF, 0x00400000, 0x3F800000, 0xBF800000, 0x4F000000, 0xCF000000, 0x4F800000, 0x5F000000]


def vfp_value(r):
    k = r.random()
    if k < 0.25:
        return r.choice(SPECIAL)
    if k < 0.5:
        return (r.getrandbits(1) << 31) | (r.randrange(0x70, 0x90) << 23) | r.getrandbits(23)   # moderate
    if k < 0.6:
        return r.getrandbits(32) & 0x807FFFFF  # denormal
    return r.getrandbits(32)


def program(seed, count, vfp):
    r = random.Random(seed)
    L = [".syntax unified", ".arch armv6k", ".fpu vfpv2", ".text", ".arm", ".global _start", "_start:",
         f"ldr r12, ={DATA:#x}", f"ldr sp, ={STACK:#x}",
         "ldr r8, =0x9E3779B9",
         # random data around the data base and below the stack
         "ldr r10, =0xFF000", "ldr r9, =0x101000",
         "1: str r8, [r10], #4", "add r8, r8, r8, ror #7", "eor r8, r8, r10", "cmp r10, r9", "blo 1b",
         "ldr r10, =0x17F000", "ldr r9, =0x180400",
         "1: str r8, [r10], #4", "add r8, r8, r8, ror #7", "eor r8, r8, r10", "cmp r10, r9", "blo 1b"]
    if vfp:
        for i in range(32):
            L += [f"ldr r11, ={vfp_value(r):#010x}", f"vmov s{i}, r11"]
        fpscr = (r.getrandbits(1) << 24) | (r.getrandbits(1) << 25)   # FZ, DN
        L += [f"ldr r11, ={fpscr:#x}", "vmsr fpscr, r11"]
    for i in range(11):
        L.append(f"ldr r{i}, =0x{r.getrandbits(32):08x}")
    L += ["b body", ".ltorg", "body:"]
    i = 0
    while i < count:
        x = r.random()
        if vfp and x < 0.30:
            v = vfp_instr(r)
            L += v if isinstance(v, list) else [v]
        elif x < 0.45:
            L.append(arm_dp(r))
        elif x < 0.50:
            L.append(arm_mul(r))
        elif x < 0.53:
            L.append(arm_dsp(r))
        elif x < 0.70:
            L.append(arm_v6(r))
        elif x < 0.80:
            L.append(arm_mem(r))
        elif x < 0.82:
            L += exclusive(r)
        elif x < 0.86:
            lab = f".La{r.getrandbits(40):x}"
            L.append(f"b{r.choice(CONDS)} {lab}")
            for _ in range(r.randrange(0, 3)):
                L.append(arm_dp(r))
                i += 1
            L.append(f"{lab}:")
        elif x < 0.93:
            n = r.randrange(3, 30)
            L += thumb_block(r, n)
            i += n
            continue
        else:
            L.append(arm_dp(r))
        i += 1
        if i % 400 == 0:
            L += ["b 2f", ".ltorg", "2:"]
    L += ["swi #0", ".ltorg"]
    return "\n".join(L) + "\n"


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--vfp", action="store_true")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, f"v6-{a.seed}{'-vfp' if a.vfp else ''}")
    with open(base + ".S", "w") as f:
        f.write(program(a.seed, a.count, a.vfp))
    out = run(["clang", "--target=armv6-none-eabi", "-c", "-o", base + ".o", base + ".S"])
    if out.strip():
        print(out[:3000])
        return 2
    run([os.path.join(LLVM, "bin", "llvm-objcopy"), "-O", "binary", "-j", ".text", base + ".o", base + ".bin"])
    steps = str(a.count * 4 + 60000)
    extra = ["--vfp"] if a.vfp else []
    u = run([UC, base + ".bin", steps] + extra).splitlines()
    s = run([RUST, base + ".bin", steps] + extra).splitlines()
    # FPSCR's cumulative exception flags (IOC DZC OFC UFC IXC IDC) are not modelled; FPSCR is
    # only ever read into lr, so ignore those bits there
    def norm(line):
        k = line.find(" lr=")
        if k < 0:
            return line
        v = int(line[k + 4:k + 12], 16) & ~0x9F
        return f"{line[:k + 4]}{v:08x}{line[k + 12:]}"
    u = [norm(l) for l in u]
    s = [norm(l) for l in s]
    n = min(len(u), len(s))
    for i in range(n):
        if u[i] != s[i]:
            print(f"seed {a.seed}{' vfp' if a.vfp else ''}: traces differ at step {i} of {n}")
            for j in range(max(0, i - 2), min(n, i + 2)):
                print(f"  uc   {u[j]}")
                print(f"  rust {s[j]}")
            if i > 0:
                pc = int(u[i - 1][:8], 16)
                dis = run([os.path.join(LLVM, "bin", "llvm-objdump"), "-d", "--triple=armv6", "--mattr=+vfp2",
                           f"--start-address={pc}", f"--stop-address={pc + 4}", base + ".o"])
                print("  at", " ".join(l.strip() for l in dis.splitlines()[-1:]))
            return 1
    if len(u) != len(s):
        print(f"seed {a.seed}: lengths differ ({len(u)} uc, {len(s)} rust); last uc: {u[-1][:60]}; last rust: {s[-1][:60]}")
        return 1
    end = u[-1] if u else ""
    thumb = sum(1 for l in u if l[9:10] == "T")
    print(f"seed {a.seed}{' vfp' if a.vfp else ''}: {n} lines identical ({thumb} Thumb); {end}")
    if not a.keep:
        os.remove(base + ".o")
    return 0


if __name__ == "__main__":
    sys.exit(main())
