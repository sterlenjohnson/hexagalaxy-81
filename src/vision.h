#pragma once
/* Picture encoders (mmproj files): Inkling 2 Mini (inkling2v) and Qwen4 (qwen3vl_merger). */
#include <stddef.h>
typedef struct vision vision;
typedef struct { int w, h, E; float *rows; } vis_embd;       /* rows [w * h][E]: one per picture token, row by row */
vision *vis_load(const char *path, int threads);
void vis_free(vision *v);
int vis_dim(const vision *v);
/* decoded RGB, turned upright and resized to multiples of `align` within the pixel limits; free() it. w0 x h0: size before */
unsigned char *vis_pixels(const unsigned char *data, size_t len, int align, long min_px, long max_px, int *w, int *h, int *w0, int *h0);
/* encode a JPEG / PNG / GIF / BMP / PPM; max_tokens 0 = default. Returns 0, free(out->rows) */
int vis_encode_file(vision *v, const char *path, int max_tokens, vis_embd *out);
int vis_encode_mem(vision *v, const unsigned char *data, size_t len, int max_tokens, vis_embd *out);
