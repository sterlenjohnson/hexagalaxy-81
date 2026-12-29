#pragma once
/* Prompt-lookup (n-gram) speculative drafter (Step 4.2).
 *
 * Searches the token history hist[0..pos] for the most recent prior occurrence
 * of the current 4-gram or 3-gram suffix and proposes up to max_n following
 * tokens. Costs microseconds (zero model compute) and speeds up editing,
 * summarization, and code-refactoring prompts while leaving greedy and sampled
 * outputs identical (every proposal is verified by the target model).
 *
 * FOLD8_PROMPT_DRAFT=0 disables (default 1). */

#include <stdlib.h>
#include <string.h>

static inline int prompt_draft_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("FOLD8_PROMPT_DRAFT");
        v = (e && *e) ? (strcmp(e, "0") != 0) : 1;
    }
    return v;
}

static inline int prompt_draft_propose(const int *hist, int pos, int max_n, int *out) {
    if (!hist || !out || pos < 3 || max_n <= 0) return 0;
    const int last = hist[pos];
    for (int L = 4; L >= 3; L--) {
        if (pos < L) continue;
        const int *suf = hist + (pos - L + 1);
        /* Skip constant runs (e.g. padding or repeated dummy tokens) */
        int varied = 0;
        for (int k = 0; k < L - 1; k++) if (suf[k] != last) { varied = 1; break; }
        if (!varied) continue;
        for (int i = pos - L; i >= 0; i--) {
            if (hist[i + L - 1] != last) continue;
            int eq = 1;
            for (int k = 0; k < L - 1; k++) {
                if (hist[i + k] != suf[k]) { eq = 0; break; }
            }
            if (!eq) continue;
            int avail = pos - (i + L) + 1;
            if (avail <= 0) continue;
            int got = avail < max_n ? avail : max_n;
            for (int k = 0; k < got; k++) out[k] = hist[i + L + k];
            return got;
        }
    }
    return 0;
}
