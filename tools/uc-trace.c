/* The reference for arm-core's ARMv6: run a flat binary on Unicorn's ARM1136 (QEMU's model) in
 * user mode, printing the CPU state before each instruction in arm-core's trace format
 * (arm-trace prints the same), so tools/v6-fuzz.py can compare them line by line.
 *
 *   uc-trace PROG.bin STEPS [--vfp]
 *
 * Memory: 2 MB at 0, the program at 0. The VFP is enabled; SCTLR has U set and A clear
 * (unaligned word and halfword accesses allowed), as EKA2 runs an ARM1136. A SWI or an
 * undefined instruction ends the run with a "stop" line. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unicorn/unicorn.h>

#define MEM (2u << 20)
#define CPSR_MASK 0xF80F0220u /* N Z C V Q, GE, E, T: what the two can agree on in user mode */

static int stopped;
static void on_intr(uc_engine *uc, uint32_t intno, void *user)
{
	stopped = intno ? (int)intno : -1;
	uc_emu_stop(uc);
}

static uint32_t reg(uc_engine *uc, int r)
{
	uint32_t v = 0;
	uc_reg_read(uc, r, &v);
	return v;
}

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: uc-trace PROG.bin STEPS [--vfp]\n");
		return 2;
	}
	long steps = atol(argv[2]);
	int vfp = argc > 3 && !strcmp(argv[3], "--vfp");
	FILE *f = fopen(argv[1], "rb");
	if (!f) {
		perror(argv[1]);
		return 1;
	}
	static uint8_t prog[MEM];
	size_t n = fread(prog, 1, MEM, f);
	fclose(f);

	uc_engine *uc;
	uc_err e = uc_open(UC_ARCH_ARM, UC_MODE_ARM, &uc);
	if (e) {
		fprintf(stderr, "uc_open: %s\n", uc_strerror(e));
		return 1;
	}
	int model = UC_CPU_ARM_1136;
	uc_ctl_set_cpu_model(uc, model);
	uc_mem_map(uc, 0, MEM, UC_PROT_ALL);
	uc_mem_write(uc, 0, prog, n);

	uint32_t v = 0x00F00000; /* CPACR: cp10 and cp11 full access */
	uc_reg_write(uc, UC_ARM_REG_C1_C0_2, &v);
	v = 0x40000000; /* FPEXC.EN */
	uc_reg_write(uc, UC_ARM_REG_FPEXC, &v);
	uc_arm_cp_reg sctlr = { .cp = 15, .is64 = 0, .sec = 0, .crn = 1, .crm = 0, .opc1 = 0, .opc2 = 0, .val = 0 };
	uc_reg_read(uc, UC_ARM_REG_CP_REG, &sctlr);
	sctlr.val = (sctlr.val | (1u << 22)) & ~2ull;
	uc_reg_write(uc, UC_ARM_REG_CP_REG, &sctlr);
	v = 0x10; /* user mode, ARM, flags clear */
	uc_reg_write(uc, UC_ARM_REG_CPSR, &v);

	uc_hook h;
	uc_hook_add(uc, &h, UC_HOOK_INTR, on_intr, NULL, 1, 0);

	static const int R[] = { UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_R3, UC_ARM_REG_R4,
		UC_ARM_REG_R5, UC_ARM_REG_R6, UC_ARM_REG_R7, UC_ARM_REG_R8, UC_ARM_REG_R9, UC_ARM_REG_R10,
		UC_ARM_REG_R11, UC_ARM_REG_R12, UC_ARM_REG_SP, UC_ARM_REG_LR };
	for (long i = 0; i < steps; i++) {
		uint32_t pc = reg(uc, UC_ARM_REG_PC), cpsr = reg(uc, UC_ARM_REG_CPSR);
		printf("%08x %c %08x", pc, (cpsr & 0x20) ? 'T' : 'A', (cpsr & CPSR_MASK) | 0x10);
		static const char *nm[] = { "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr" };
		for (int r = 0; r < 15; r++)
			printf(" %s=%08x", nm[r], reg(uc, R[r]));
		if (vfp) {
			for (int s = 0; s < 32; s++)
				printf(" s%d=%08x", s, reg(uc, UC_ARM_REG_S0 + s));
			printf(" fpscr=%08x", reg(uc, UC_ARM_REG_FPSCR) & 0xF3C00000u);
		}
		printf("\n");
		stopped = 0;
		e = uc_emu_start(uc, pc | ((cpsr & 0x20) ? 1 : 0), MEM, 0, 1);
		if (stopped || e) {
			printf("stop %s at %08x\n", stopped == 2 ? "swi" : stopped == 1 ? "undefined" : e ? uc_strerror(e) : "exception", pc);
			break;
		}
	}
	uc_close(uc);
	return 0;
}
