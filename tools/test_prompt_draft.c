#include "prompt_draft.h"
#include <stdio.h>

int main(void) {
    int out[8];
    /* 1. No match on short or unique history */
    int h0[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    if (prompt_draft_propose(h0, 7, 4, out) != 0) {
        fprintf(stderr, "prompt_draft: unexpected match on unique sequence\n"); return 1;
    }
    /* 2. Constant run ignored */
    int h1[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    if (prompt_draft_propose(h1, 7, 4, out) != 0) {
        fprintf(stderr, "prompt_draft: matched constant run\n"); return 1;
    }
    /* 3. Exact 4-gram match preferred over earlier 3-gram match */
    int h2[18] = { 10, 20, 30, 99, 98,  10, 11, 20, 30, 41, 42, 43, 44,  10, 11, 20, 30 };
    /* pos=16: suffix4 = (10,11,20,30) matches at i=5 -> next tokens 41,42,43,44 */
    int got = prompt_draft_propose(h2, 16, 4, out);
    if (got != 4 || out[0] != 41 || out[1] != 42 || out[2] != 43 || out[3] != 44) {
        fprintf(stderr, "prompt_draft: 4-gram match failed (got=%d, %d %d %d %d)\n",
                got, out[0], out[1], out[2], out[3]); return 1;
    }
    /* 4. Most recent 3-gram wins when 4-gram does not match */
    int h3[16] = { 1, 2, 3, 70, 71,  1, 2, 3, 80, 81, 82,  9, 1, 2, 3 };
    /* pos=14: suffix4 = (9,1,2,3) no match; suffix3 = (1,2,3) most recent at i=5 -> 80,81,82 */
    got = prompt_draft_propose(h3, 14, 3, out);
    if (got != 3 || out[0] != 80 || out[1] != 81 || out[2] != 82) {
        fprintf(stderr, "prompt_draft: 3-gram recency failed (got=%d, %d %d %d)\n",
                got, out[0], out[1], out[2]); return 1;
    }
    /* 5. Respects max_n cap and never reads past pos */
    int h4[10] = { 5, 6, 7, 50, 51, 5, 6, 7 };
    got = prompt_draft_propose(h4, 7, 7, out);
    if (got != 5 || out[0] != 50 || out[1] != 51 || out[2] != 5 || out[3] != 6 || out[4] != 7) {
        fprintf(stderr, "prompt_draft: avail clamp failed (got=%d)\n", got); return 1;
    }
    got = prompt_draft_propose(h4, 7, 2, out);
    if (got != 2 || out[0] != 50 || out[1] != 51) {
        fprintf(stderr, "prompt_draft: max_n clamp failed (got=%d)\n", got); return 1;
    }
    printf("prompt_draft: ok\n");
    return 0;
}
