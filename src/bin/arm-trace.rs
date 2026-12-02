//! Run a flat binary on arm-core as an ARM1136 in user mode (high-level mode: a SWI or an
//! undefined instruction ends the run), printing the CPU state before each instruction in the
//! format tools/uc-trace.c prints for Unicorn's ARM1136, for tools/v6-fuzz.py.
//!
//!   arm-trace PROG.bin STEPS [--vfp]

use arm_core::{Bus, Cpu, Event};

const MEM: usize = 2 << 20;
const CPSR_MASK: u32 = 0xF80F_0220;

struct Flat(Vec<u8>);

impl Bus for Flat {
    fn read(&mut self, pa: u32, size: u32) -> Option<u32> {
        let a = pa as usize;
        let b = self.0.get(a..a + size as usize)?;
        Some(b.iter().rev().fold(0, |v, &x| (v << 8) | x as u32))
    }
    fn write(&mut self, pa: u32, size: u32, val: u32) -> bool {
        let a = pa as usize;
        match self.0.get_mut(a..a + size as usize) {
            Some(b) => {
                for (i, x) in b.iter_mut().enumerate() {
                    *x = (val >> (8 * i)) as u8;
                }
                true
            }
            None => false,
        }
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
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: arm-trace PROG.bin STEPS [--vfp]");
        std::process::exit(2);
    }
    let mut mem = std::fs::read(&args[1]).expect("program");
    mem.resize(MEM, 0);
    let steps: u64 = args[2].parse().expect("steps");
    let vfp = args.get(3).map(String::as_str) == Some("--vfp");
    let mut bus = Flat(mem);
    let mut cpu = Cpu::new_arm1136_user(0);
    let mut out = String::new();
    use std::fmt::Write;
    for _ in 0..steps {
        let r = &cpu.regs;
        let _ = write!(out, "{:08x} {} {:08x}", r[15], if cpu.t { 'T' } else { 'A' }, (cpu.cpsr() & CPSR_MASK) | 0x10);
        for (i, n) in ["r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr"].iter().enumerate() {
            let _ = write!(out, " {n}={:08x}", r[i]);
        }
        if vfp {
            for s in 0..32 {
                let _ = write!(out, " s{s}={:08x}", cpu.vfp.s[s]);
            }
            let _ = write!(out, " fpscr={:08x}", cpu.vfp.fpscr & 0xF3C0_0000);
        }
        out.push('\n');
        let pc = cpu.regs[15];
        match cpu.step(&mut bus) {
            Event::None => {}
            Event::Swi(_) => {
                let _ = writeln!(out, "stop swi at {pc:08x}");
                break;
            }
            Event::Undefined(_) => {
                let _ = writeln!(out, "stop undefined at {pc:08x}");
                break;
            }
            e => {
                let _ = writeln!(out, "stop {e:?} at {pc:08x}");
                break;
            }
        }
    }
    print!("{out}");
}
