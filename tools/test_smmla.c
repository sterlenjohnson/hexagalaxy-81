#include <arm_neon.h>
#include <stdio.h>
int main(void) {
    int8_t A[16] = {0}, B[16] = {0};
    A[0] = 1; A[8] = 10;       /* group0 byte0 = 1, group1 byte0 = 10 */
    B[0] = 2; B[8] = 3;        /* group0 byte0 = 2, group1 byte0 = 3 */
    A[1] = 4; B[9] = 5;        /* group0 byte1 * group1 byte1 */
    int8x16_t va = vld1q_s8(A), vb = vld1q_s8(B);
    int32x4_t r = vmmlaq_s32(vdupq_n_s32(0), va, vb);
    int32_t o[4]; vst1q_s32(o, r);
    printf("lanes: %d %d %d %d\n", o[0], o[1], o[2], o[3]);
    return 0;
}
