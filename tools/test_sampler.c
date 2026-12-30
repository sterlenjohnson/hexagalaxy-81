/* Sampling must remain bounded even when a caller supplies non-finite values. */
#include "../src/qwen4.c"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures;

static void check(const char *name, float temp, float rep_pen, float top_p, float a, float b) {
    qwen4_model m;
    memset(&m, 0, sizeof m);
    m.c.n_vocab = 2;
    float logits[2] = { a, b };
    sampler s = { .temp = temp, .top_k = 2, .top_p = top_p, .rep_pen = rep_pen, .rng = 1 };
    const int recent[1] = { 0 };
    const int id = qwen4_sample(&m, logits, &s, recent, 1);
    if (id < 0 || id >= m.c.n_vocab) {
        fprintf(stderr, "FAIL %s: token %d\n", name, id);
        failures++;
    }
}

int main(void) {
    check("infinite repeat penalty", 1.0f, INFINITY, 1.0f, 0.0f, 0.0f);
    check("NaN repeat penalty", 1.0f, NAN, 1.0f, 0.0f, 0.0f);
    check("NaN temperature", NAN, 1.0f, 1.0f, 0.0f, 0.0f);
    check("NaN logits", 1.0f, 1.0f, 1.0f, NAN, NAN);
    if (!failures) puts("PASS");
    return failures != 0;
}
