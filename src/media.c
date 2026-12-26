#include "media.h"
#include "audio.h"
#include "vision.h"
#include "gemma_enc.h"
#include <glob.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { uint64_t hash; int first, w, h; } pic;
static struct { int kind, E, th; media_opts o; char mm[1024], wh[1024], sn[1024]; float *rows; int n; pic *p; int np; } M;

static int first_of(const char *pat, char *out, size_t cap) { glob_t g; int ok = !glob(pat, 0, NULL, &g) && g.gl_pathc; if (ok) snprintf(out, cap, "%s", g.gl_pathv[0]); globfree(&g); return ok; }
void media_init(const char *path, int kind, int threads, const media_opts *o) {
    M.kind = kind; M.th = threads > 6 ? 6 : threads < 1 ? 1 : threads; if (o) M.o = *o;
    const char *s = strrchr(path, '/'); char d[800], b[1024]; if (s) snprintf(d, sizeof d, "%.*s", (int)(s - path), path); else strcpy(d, ".");
    if (M.o.mmproj) snprintf(M.mm, sizeof M.mm, "%s", M.o.mmproj); else { snprintf(b, sizeof b, "%s/mmproj-*.gguf", d); first_of(b, M.mm, sizeof M.mm); }
    static const char *const at[] = { "", "/../hearing", "/hearing", "/../../hearing" };
    for (int i = 0; i < 4; i++) {
        if (!M.wh[0]) { snprintf(b, sizeof b, "%s%s/whisper-*.gguf", d, at[i]); if (M.o.whisper) snprintf(M.wh, sizeof M.wh, "%s", M.o.whisper); else first_of(b, M.wh, sizeof M.wh); }
        if (!M.sn[0]) { snprintf(b, sizeof b, "%s%s/ast-*.gguf", d, at[i]); if (M.o.sounds) snprintf(M.sn, sizeof M.sn, "%s", M.o.sounds); else first_of(b, M.sn, sizeof M.sn); }
    }
}
int media_largest(void) { int b = 0; for (int i = 0; i < M.np; i++) if (M.p[i].h > 1 && M.p[i].w * M.p[i].h > b) b = M.p[i].w * M.p[i].h; return b; }
int media_check(int E) { if (!M.n || M.E == E) return 0; fprintf(stderr, "%s belongs to another model (embedding %d, not %d)\n", M.mm, M.E, E); return -1; }
int media_can_see(void) { return M.kind != MEDIA_NONE && M.mm[0]; }
const float *media_row(int k) { static float *zero; if (k >= 0 && k < M.n) return M.rows + (size_t)k * M.E; if (!zero) zero = calloc(8192, 4); return zero; }
int media_place(int k, int *w, int *h) { for (int i = 0; i < M.np; i++) if (k >= M.p[i].first && k < M.p[i].first + M.p[i].w * M.p[i].h) { *w = M.p[i].w; *h = M.p[i].h; return k - M.p[i].first; } *w = *h = 1; return 0; }
static int keep_rows(uint64_t h, vis_embd *e) {              /* takes e->rows; returns the index of the new entry */
    M.E = e->E; const int c = e->w * e->h; M.rows = realloc(M.rows, sizeof(float) * (size_t)(M.n + c) * M.E); memcpy(M.rows + (size_t)M.n * M.E, e->rows, sizeof(float) * (size_t)c * M.E); free(e->rows);
    M.p = realloc(M.p, sizeof(pic) * (size_t)(M.np + 1)); M.p[M.np] = (pic){ h, M.n, e->w, e->h }; M.n += c; return M.np++;
}
static uint64_t hash_of(uint64_t h, const void *d, size_t n) { const unsigned char *p = d; h ^= 1469598103934665603ull; for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull; return h; }
static int seen(uint64_t h) { for (int i = 0; i < M.np; i++) if (M.p[i].hash == h) return i; return -1; }
static unsigned char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long l = ftell(f); rewind(f); if (l <= 0 || l > 256l << 20) { fprintf(stderr, "%s: unexpected size\n", path); fclose(f); return NULL; }
    unsigned char *b = malloc((size_t)l); if (fread(b, 1, (size_t)l, f) != (size_t)l) { free(b); b = NULL; } fclose(f); *n = (size_t)l; return b;
}
char *media_picture(const char *name, const unsigned char *data, size_t len) {
    if (M.kind == MEDIA_NONE) { fprintf(stderr, "this model has no picture encoder; use Inkling 2 Mini or Qwen4 for pictures\n"); return NULL; }
    if (!M.mm[0]) { fprintf(stderr, "no picture encoder found: put the model's mmproj-*.gguf next to it or pass --mmproj\n"); return NULL; }
    unsigned char *own = NULL; if (!data) { if (!(own = slurp(name, &len))) return NULL; data = own; }
    const uint64_t h = hash_of((uint64_t)M.o.picture_tokens, data, len); int at = seen(h);         /* seen before: same ids, so prefix reuse keeps working */
    if (at < 0) {
        vis_embd e; int bad;
        if (M.kind == MEDIA_GEMMA) { gemma_enc *g = gme_load(M.mm, M.th); bad = !g || gme_picture(g, data, len, M.o.picture_tokens, &e); gme_free(g); }
        else { vision *v = vis_load(M.mm, M.th); bad = !v || vis_encode_mem(v, data, len, M.o.picture_tokens, &e); vis_free(v); }
        if (bad) { free(own); return NULL; }
        at = keep_rows(h, &e);
    }
    free(own); char *s = malloc(128);
    snprintf(s, 128, M.kind == MEDIA_GEMMA ? "<|image>\x01P%d\x02<image|>" : M.kind == MEDIA_QWEN ? "<|vision_start|>\x01P%d\x02<|vision_end|>" : "<|message_user|><|content_image|>\x01P%d\x02<|end_message|>", at); return s;
}
static float *samples(const char *name, const unsigned char *data, size_t len, size_t *n) { return data ? aud_load_mem(data, len, n) : aud_load(name, n); }
char *media_transcript(const char *name, const unsigned char *data, size_t len, const char *lang, int times) {
    if (!M.wh[0]) { fprintf(stderr, "no speech model found (whisper-*.gguf in ../hearing, or --whisper)\n"); return NULL; }
    size_t n; float *x = samples(name, data, len, &n); if (!x) return NULL;
    whisper *w = whi_load(M.wh, M.th); char *t = w ? whi_run(w, x, n, lang ? lang : M.o.lang, times) : NULL; whi_free(w); free(x); return t;
}
static char *hear(const char *name, const unsigned char *data, size_t len);
/* Gemma 4: the sound itself, in stretches of 30 seconds */
static char *hear_rows(const char *name, const unsigned char *data, size_t len) {
    size_t n; float *x = samples(name, data, len, &n); if (!x) return NULL;
    const size_t seg = 30 * 16000; char *s = calloc(n / seg + 1, 64); size_t k = 0; gemma_enc *g = NULL;
    for (size_t o = 0; o < n; o += seg) {
        const size_t c = n - o < seg ? n - o : seg; if (o && c < 1600) break;
        const uint64_t h = hash_of(77, x + o, c * 4); int at = seen(h);
        if (at < 0) { if (!g && !(g = gme_load(M.mm, M.th))) break; vis_embd e = { 0, 1, gme_dim(g), NULL }; if (!(e.rows = gme_sound(g, x + o, c, &e.w))) break; at = keep_rows(h, &e); }
        k += (size_t)sprintf(s + k, "<|audio>\x01P%d\x02<audio|>", at);
    }
    gme_free(g); if (!k) { free(x); free(s); return NULL; }
    /* it follows speech very well but names other sounds badly (2 of 12 test clips): add the labels */
    char *l = NULL; if (M.sn[0] && !getenv("GEMMA_NO_LABELS")) { sounds *q = snd_load(M.sn, M.th); if (q) l = snd_run(q, x, n); snd_free(q); }
    free(x); if (l && l[0]) { const size_t c = k + strlen(l) + 96; s = realloc(s, c); snprintf(s + k, c - k, "\n[Sound labels for this recording, with confidence: %s]\n", l); }
    free(l); return s;
}
char *media_sound(const char *name, const unsigned char *data, size_t len) {     /* chat clients send the whole conversation every time: remember what was heard */
    static struct { uint64_t h; char *s; } c[16]; static int n; uint64_t h = 1469598103934665603ull;
    if (M.kind == MEDIA_GEMMA && M.mm[0] && !getenv("GEMMA_TRANSCRIBE")) return hear_rows(name, data, len);
    if (!data) return hear(name, data, len);
    for (size_t i = 0; i < len; i++) h = (h ^ data[i]) * 1099511628211ull;
    for (int i = 0; i < 16; i++) if (c[i].s && c[i].h == h) return strdup(c[i].s);
    char *s = hear(name, data, len); if (s) { free(c[n % 16].s); c[n % 16].h = h; c[n++ % 16].s = strdup(s); } return s;
}
static char *hear(const char *name, const unsigned char *data, size_t len) {
    if (!M.wh[0] && !M.sn[0]) { fprintf(stderr, "no hearing models found (whisper-*.gguf and ast-*.gguf in ../hearing, or --whisper / --sounds)\n"); return NULL; }
    size_t n; float *x = samples(name, data, len, &n); if (!x) return NULL;
    char *t = NULL, *l = NULL; const double sec = (double)n / 16000;
    if (M.sn[0]) { sounds *s = snd_load(M.sn, M.th); if (s) l = snd_run(s, x, n); snd_free(s); }
    if (M.wh[0]) { whisper *w = whi_load(M.wh, M.th); if (w) t = whi_run(w, x, n, M.o.lang, sec > 30); whi_free(w); }
    free(x); const char *b = name ? strrchr(name, '/') : NULL; b = b ? b + 1 : name ? name : "sound"; const size_t cap = strlen(b) + (t ? strlen(t) : 0) + (l ? strlen(l) : 0) + 400; char *s = malloc(cap); size_t k = 0;
    k += (size_t)snprintf(s + k, cap - k, "[Sound recording \"%s\", %.0f seconds.\n", b, sec);
    if (l) k += (size_t)snprintf(s + k, cap - k, "Sounds heard (label and confidence): %s\n", l[0] ? l : "nothing recognizable");
    if (t) k += (size_t)snprintf(s + k, cap - k, "Words spoken: %s\n", t[0] ? t : "none");
    snprintf(s + k - 1, cap - k, "]\n"); free(t); free(l); return s;
}
int media_encode(tokenizer *t, const char *text, int *ids, int cap, int special) {
    int n = 0;
    for (const char *p = text;;) {
        const char *q = strchr(p, '\x01'), *e = q ? strchr(q, '\x02') : NULL; int at = -1; if (e && q[1] == 'P') at = atoi(q + 2);
        if (!e) { if (*p || !n) { int k = tok_encode(t, p, ids + n, cap - n, special); if (k < 0) return k; n += k; } return n; }
        if (q > p) { char *s = strndup(p, (size_t)(q - p)); int k = tok_encode(t, s, ids + n, cap - n, special); free(s); if (k < 0) return k; n += k; }
        if (at >= 0 && at < M.np) for (int i = 0; i < M.p[at].w * M.p[at].h; i++) { if (n >= cap) return -1; ids[n++] = MEDIA_ID + M.p[at].first + i; }
        p = e + 1;
    }
}
size_t media_base64(const char *s, size_t n, unsigned char **out) {
    unsigned char *o = malloc(n / 4 * 3 + 4); size_t k = 0; uint32_t v = 0; int b = 0;
    for (size_t i = 0; i < n; i++) { const char c = s[i]; const int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' || c == '-' ? 62 : c == '/' || c == '_' ? 63 : -1; if (d < 0) continue; v = v << 6 | (uint32_t)d; b += 6; if (b >= 8) { b -= 8; o[k++] = (unsigned char)(v >> b); } }
    *out = o; return k;
}
