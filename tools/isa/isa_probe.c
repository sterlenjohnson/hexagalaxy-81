/* ISA reachability probe, SM8850 / Termux EL0, fork-isolated.
 * cpuinfo lists sve sve2 sme smei8i32 smef16f32 smeb16f32 smef32f32
 * asimddp i8mm bf16 fphp asimdhp - but the SME matrix probe SIGILLed on
 * every format. This probe isolates exactly which instruction classes
 * user code can execute:
 *   sve basic   - SVE load/add/store
 *   sme smstart - SVCR streaming-mode toggle only
 *   sme za      - svzero_za (ZA array access)
 *   sme mopa    - one f32 outer product (known SIGILL, re-tested isolated)
 *   neon sdot   - int8 dot product (FEAT_DOTPROD)
 *   neon smmla  - int8 matrix multiply (FEAT_I8MM)
 *   neon bfmmla - bf16 matrix multiply, NEON encoding (FEAT_BF16, no SVE)
 *   neon f16    - full fp16 arithmetic (FEAT_FP16FP)
 * Compile: clang -march=armv9.2a+sve+sme+bf16+dotprod+i8mm -O2 */
#include <stdio.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/wait.h>
#include <arm_sme.h>
#include <arm_neon.h>

static void t_sve(void) {
    float buf[16] = {0}, out[16] = {0};
    svbool_t pg = svwhilelt_b32((uint32_t)0, (uint32_t)16);
    svfloat32_t v = svld1_f32(pg, buf);
    v = svadd_f32_m(pg, v, v);
    svst1_f32(pg, out, v);
}
static void t_smstart(void) {
    __asm__ volatile("smstart\n\tsmstop\n" ::: "memory");
}
static void t_za(void) {
    svzero_za();
}
static void t_mopa(void) __arm_streaming {
    svbool_t pg = svwhilelt_b32((uint32_t)0, (uint32_t)64);
    svfloat32_t a = svdup_f32(1.0f), b = svdup_f32(2.0f);
    svmopa_za32_f32_m(0, pg, pg, a, b);
}
static void t_sdot(void) {
    uint8x16_t a = vdupq_n_u8(1), b = vdupq_n_u8(2);
    uint32x4_t o = vdupq_n_u32(0);
    o = vdotq_u32(o, a, b);
    volatile uint32_t sink = o[0]; (void)sink;
}
static void t_smmla(void) {
    int8x16_t a = vdupq_n_s8(1), b = vdupq_n_s8(2);
    int32x4_t o = vdupq_n_s32(0);
    o = vmmlaq_s32(o, a, b);
    volatile int32_t sink = o[0]; (void)sink;
}
static void t_bfmmla(void) {
    bfloat16x8_t a = vdupq_n_bf16(1.0f);
    float32x4_t o = vdupq_n_f32(0.0f);
    o = vbfdotq_f32(o, a, a);
    volatile float sink = o[0]; (void)sink;
}
static void t_f16(void) {
    float16x8_t a = vdupq_n_f16(1.0f), b = vdupq_n_f16(1.0f);
    float16x8_t o = vdupq_n_f16(0.0f);
    __asm__ volatile("fmla %0.8h, %1.8h, %2.8h" : "+w"(o) : "w"(a), "w"(b));
}

#define RUN(name, fn)                                                        \
    do {                                                                     \
        pid_t pid = fork();                                                  \
        if (pid == 0) { alarm(5); fn(); _exit(0); }                          \
        int st = 0;                                                          \
        while (waitpid(pid, &st, 0) < 0) { }                                 \
        if (WIFSIGNALED(st))                                                 \
            printf("%-13s TRAP sig %d %s\n", name, WTERMSIG(st),             \
                   WTERMSIG(st) == SIGILL ? "(SIGILL)" :                     \
                   (WTERMSIG(st) == SIGALRM ? "(hung)" : ""));               \
        else if (WIFEXITED(st) && WEXITSTATUS(st) == 0)                      \
            printf("%-13s OK\n", name);                                      \
        else                                                                 \
            printf("%-13s status 0x%x\n", name, st);                         \
        fflush(stdout);                                                      \
    } while (0)

int main(void) {
    RUN("sve basic", t_sve);
    RUN("sme smstart", t_smstart);
    RUN("sme za", t_za);
    RUN("sme mopa f32", t_mopa);
    RUN("neon sdot", t_sdot);
    RUN("neon smmla", t_smmla);
    RUN("neon bfmmla", t_bfmmla);
    RUN("neon f16 fmla", t_f16);
    return 0;
}
