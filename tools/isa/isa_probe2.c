/* ISA probe v2: SVE vector length + SVE-era BF16/INT8 matrix features.
 * svebf16 (svbfdot) and svei8mm (svusmmla) are listed in cpuinfo; NEON
 * equivalents already verified OK. Fork-isolated like v1.
 * Compile: clang -march=armv9.2a+sve+bf16 -O2 */
#include <stdio.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/wait.h>
#include <arm_sve.h>
#include <arm_bf16.h>

static void t_svebf16(void) {
    svbfloat16_t a = svdup_bf16(1.0f);
    svfloat32_t o = svdup_f32(0.0f);
    o = svbfdot_n_f32(o, a, (bfloat16_t)1.0f);
    volatile float sink = svlastb_f32(svptrue_b32(), o); (void)sink;
}
static void t_svei8mm(void) {
    svuint8_t a = svdup_u8(1);
    svint8_t b = svdup_s8(2);
    svint32_t o = svdup_s32(0);
    o = svusmmla_s32(o, a, b);
    volatile int32_t sink = svlastb_s32(svptrue_b32(), o); (void)sink;
}

#define RUN(name, fn)                                                        \
    do {                                                                     \
        pid_t pid = fork();                                                  \
        if (pid == 0) { alarm(5); fn(); _exit(0); }                          \
        int st = 0;                                                          \
        while (waitpid(pid, &st, 0) < 0) { }                                 \
        if (WIFSIGNALED(st))                                                 \
            printf("%-10s TRAP sig %d %s\n", name, WTERMSIG(st),             \
                   WTERMSIG(st) == SIGILL ? "(SIGILL)" :                     \
                   (WTERMSIG(st) == SIGALRM ? "(hung)" : ""));               \
        else if (WIFEXITED(st) && WEXITSTATUS(st) == 0)                      \
            printf("%-10s OK\n", name);                                      \
        else                                                                 \
            printf("%-10s status 0x%x\n", name, st);                         \
        fflush(stdout);                                                      \
    } while (0)

int main(void) {
    printf("sve vl: %u bytes (%u x f32 lanes)\n",
           (unsigned)svcntb(), (unsigned)svcntw());
    RUN("sve bf16", t_svebf16);
    RUN("sve i8mm", t_svei8mm);
    return 0;
}
