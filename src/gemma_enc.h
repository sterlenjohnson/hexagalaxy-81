#pragma once
/* Gemma 4's own eyes and ears (its mmproj file): rows for the language model.
 * E2B / E4B: a small vision transformer and an audio Conformer; 12B: one projection each. */
#include <stddef.h>
#include "vision.h"
typedef struct gemma_enc gemma_enc;
int gme_is(const char *path);                                /* does this mmproj file belong to a Gemma 4 model? */
gemma_enc *gme_load(const char *path, int threads);
void gme_free(gemma_enc *g);
int gme_dim(const gemma_enc *g);
/* picture: out->w x out->h rows; max_tokens 0 = 280 (up to 1120) */
int gme_picture(gemma_enc *g, const unsigned char *data, size_t len, int max_tokens, vis_embd *out);
/* 16 kHz mono samples (at most 30 s): *T rows, 25 per second. free() the result */
float *gme_sound(gemma_enc *g, const float *x, size_t n, int *T);
