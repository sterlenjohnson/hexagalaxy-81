#include "media.h"
#include "audio.h"
#include "vision.h"
#include "gemma_enc.h"
#include <glob.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#define MEDIA_MAX_BYTES (512ULL << 20) /* cap global media embedding cache at 512 MiB */
typedef struct { uint64_t hash; int first, w, h; int picture; } pic;
static struct { int kind, E, th; media_opts o; char mm[1024], wh[1024], sn[1024]; float *rows; int n; pic *p; int np; uint64_t nonce; int nonce_ready; } M;

static uint64_t media_nonce(void) {
    if (!M.nonce_ready) {
        uint64_t v = 0;
        int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            if (read(fd, &v, sizeof v) != (ssize_t)sizeof v) v = 0;
            close(fd);
        }
        if (!v) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            v = ((uint64_t)ts.tv_sec * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)ts.tv_nsec << 17) ^ ((uint64_t)getpid() * 0xbf58476d1ce4e5b9ULL);
            if (!v) v = 0x517cc1b727220a95ULL;
        }
        M.nonce = v;
        M.nonce_ready = 1;
    }
    return M.nonce;
}

static int first_of(const char *pat, char *out, size_t cap) {
    glob_t g = { 0 }; int ok = !glob(pat, 0, NULL, &g) && g.gl_pathc;
    if (ok) {
        const int n = snprintf(out, cap, "%s", g.gl_pathv[0]);
        if (n < 0 || (size_t)n >= cap) { fprintf(stderr, "media: path is too long: %s\n", g.gl_pathv[0]); out[0] = 0; ok = 0; }
    }
    globfree(&g); return ok;
}
static int copy_path(char *out, size_t cap, const char *path) {
    const int n = snprintf(out, cap, "%s", path ? path : "");
    if (n < 0 || (size_t)n >= cap) { fprintf(stderr, "media: path is too long: %s\n", path ? path : ""); out[0] = 0; return -1; }
    return 0;
}
void media_init(const char *path, int kind, int threads, const media_opts *o) {
    M.kind = kind; M.th = threads > 6 ? 6 : threads < 1 ? 1 : threads; M.o = o ? *o : (media_opts){ 0 };
    M.mm[0] = M.wh[0] = M.sn[0] = 0;
    if (!path) path = "";
    const char *s = strrchr(path, '/'); char d[800], b[1024];
    const size_t dl = s ? (size_t)(s - path) : 1;
    if (dl >= sizeof d) { fprintf(stderr, "media: model directory is too long\n"); return; }
    if (s) { memcpy(d, path, dl); d[dl] = 0; } else strcpy(d, ".");
    if (M.o.mmproj) copy_path(M.mm, sizeof M.mm, M.o.mmproj);
    else {
        const int n = snprintf(b, sizeof b, "%s/mmproj-*.gguf", d);
        if (n < 0 || (size_t)n >= sizeof b) fprintf(stderr, "media: picture model pattern is too long\n");
        else first_of(b, M.mm, sizeof M.mm);
    }
    static const char *const at[] = { "", "/../hearing", "/hearing", "/../../hearing" };
    if (M.o.whisper) copy_path(M.wh, sizeof M.wh, M.o.whisper);
    else for (int i = 0; i < 4 && !M.wh[0]; i++) {
        const int n = snprintf(b, sizeof b, "%s%s/whisper-*.gguf", d, at[i]);
        if (n < 0 || (size_t)n >= sizeof b) fprintf(stderr, "media: speech model pattern is too long\n");
        else first_of(b, M.wh, sizeof M.wh);
    }
    if (M.o.sounds) copy_path(M.sn, sizeof M.sn, M.o.sounds);
    else for (int i = 0; i < 4 && !M.sn[0]; i++) {
        const int n = snprintf(b, sizeof b, "%s%s/ast-*.gguf", d, at[i]);
        if (n < 0 || (size_t)n >= sizeof b) fprintf(stderr, "media: sound model pattern is too long\n");
        else first_of(b, M.sn, sizeof M.sn);
    }
}
static int media_row_count(const vis_embd *e, size_t *out) {
    if (!e || !out || e->w <= 0 || e->h <= 0 || e->E <= 0) return -1;
    const size_t w = (size_t)e->w, h = (size_t)e->h;
    if (w > SIZE_MAX / h) return -1;
    *out = w * h;
    return 0;
}
int media_largest(void) {
    int b = 0;
    for (int i = 0; i < M.np; i++) if (M.p[i].picture) {
        const size_t rows = (size_t)M.p[i].w * (size_t)M.p[i].h;
        if (rows > (size_t)b) b = (int)rows; /* keep_rows bounds this to INT_MAX */
    }
    return b;
}
int media_check(int E) { if (!M.n || M.E == E) return 0; fprintf(stderr, "%s belongs to another model (embedding %d, not %d)\n", M.mm, M.E, E); return -1; }
int media_can_see(void) { return M.kind != MEDIA_NONE && M.mm[0]; }
const float *media_row(int k) {
    static float *zero; static size_t zero_n;
    if (k >= 0 && k < M.n && M.rows && M.E > 0) return M.rows + (size_t)k * (size_t)M.E;
    const size_t need = M.E > 0 ? (size_t)M.E : 1;
    if (!zero || zero_n < need) {
        free(zero); zero = calloc(need, sizeof *zero); zero_n = zero ? need : 0;
    }
    return zero;
}
int media_place(int k, int *w, int *h) {
    if (w) *w = 1; if (h) *h = 1;
    if (!w || !h || k < 0) return 0;
    for (int i = 0; i < M.np; i++) {
        const size_t first = (size_t)M.p[i].first;
        const size_t rows = (size_t)M.p[i].w * (size_t)M.p[i].h;
        if ((size_t)k >= first && (size_t)k - first < rows) {
            *w = M.p[i].w; *h = M.p[i].h; return k - M.p[i].first;
        }
    }
    return 0;
}
int media_is_picture(int k) {
    if (k < 0) return 0;
    for (int i = 0; i < M.np; i++) {
        const size_t first = (size_t)M.p[i].first;
        const size_t rows = (size_t)M.p[i].w * (size_t)M.p[i].h;
        if ((size_t)k >= first && (size_t)k - first < rows) return M.p[i].picture;
    }
    return 0;
}
static int keep_rows(uint64_t h, vis_embd *e, int picture) { /* takes e->rows; returns the new entry index */
    size_t c = 0;
    const size_t max_rows = (size_t)INT_MAX - (size_t)MEDIA_ID;
    if (media_row_count(e, &c) || !e->rows || M.n < 0 || M.np < 0 ||
        (size_t)M.n > max_rows || c > max_rows - (size_t)M.n || M.np == INT_MAX) goto fail;
    const size_t total = (size_t)M.n + c, E = (size_t)e->E;
    if (total > SIZE_MAX / E || total * E > SIZE_MAX / sizeof(float) ||
        total * E * sizeof(float) > MEDIA_MAX_BYTES ||
        (size_t)M.np + 1 > SIZE_MAX / sizeof *M.p) goto fail;
    float *rows = realloc(M.rows, total * E * sizeof *rows);
    if (!rows) goto fail;
    M.rows = rows;
    pic *p = realloc(M.p, ((size_t)M.np + 1) * sizeof *p);
    if (!p) goto fail;
    M.p = p;
    memcpy(M.rows + (size_t)M.n * E, e->rows, c * E * sizeof *rows);
    const int at = M.np;
    M.p[at] = (pic){ h, M.n, e->w, e->h, picture };
    M.E = e->E; M.n += (int)c; M.np++;
    free(e->rows); e->rows = NULL;
    return at;
fail:
    free(e ? e->rows : NULL);
    if (e) e->rows = NULL;
    return -1;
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
        vis_embd e = { 0 }; int bad;
        if (M.kind == MEDIA_GEMMA) { gemma_enc *g = gme_load(M.mm, M.th); bad = !g || gme_picture(g, data, len, M.o.picture_tokens, &e); gme_free(g); }
        else { vision *v = vis_load(M.mm, M.th); bad = !v || vis_encode_mem(v, data, len, M.o.picture_tokens, &e); vis_free(v); }
        if (bad) { free(own); return NULL; }
        at = keep_rows(h, &e, 1);
        if (at < 0) { free(own); return NULL; }
    }
    free(own); char *s = malloc(160);
    if (!s) return NULL;
    const unsigned long long nc = (unsigned long long)media_nonce();
    snprintf(s, 160, M.kind == MEDIA_GEMMA ? "<|image>\x01P%016llx:%d\x02<image|>" : M.kind == MEDIA_QWEN ? "<|vision_start|>\x01P%016llx:%d\x02<|vision_end|>" : "<|message_user|><|content_image|>\x01P%016llx:%d\x02<|end_message|>", nc, at);
    return s;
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
    const size_t seg = 30 * 16000; char *s = calloc(n / seg + 1, 96); size_t k = 0; gemma_enc *g = NULL; int failed = 0;
    if (!s) { free(x); return NULL; }
    const unsigned long long nc = (unsigned long long)media_nonce();
    for (size_t o = 0; o < n; o += seg) {
        const size_t c = n - o < seg ? n - o : seg; if (o && c < 1600) break;
        const uint64_t h = hash_of(77, x + o, c * 4); int at = seen(h);
        if (at < 0) {
            if (!g && !(g = gme_load(M.mm, M.th))) { failed = 1; break; }
            vis_embd e = { 0, 1, gme_dim(g), NULL };
            if (!(e.rows = gme_sound(g, x + o, c, &e.w))) { failed = 1; break; }
            at = keep_rows(h, &e, 0);
            if (at < 0) { failed = 1; break; }
        }
        k += (size_t)sprintf(s + k, "<|audio>\x01P%016llx:%d\x02<audio|>", nc, at);
    }
    gme_free(g); if (failed || !k) { free(x); free(s); return NULL; }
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
static int parse_media_marker(const char *q, const char *e, int *at_out) {
    /* Require exact "\x01P<16-hex-nonce>:<non-neg-int>\x02" matching this process's nonce. */
    if (!M.nonce_ready || !q || !e || e - q < 20 || q[0] != '\x01' || q[1] != 'P') return 0;
    char expect[20];
    snprintf(expect, sizeof expect, "%016llx:", (unsigned long long)M.nonce);
    if (memcmp(q + 2, expect, 17) != 0) return 0;
    const char *p = q + 19;
    if (p >= e) return 0;
    long v = 0;
    for (; p < e; p++) {
        if (*p < '0' || *p > '9') return 0;
        if (v > (INT_MAX - (*p - '0')) / 10) return 0;
        v = v * 10 + (*p - '0');
    }
    *at_out = (int)v;
    return 1;
}
int media_encode(tokenizer *t, const char *text, int *ids, int cap, int special) {
    int n = 0;
    for (const char *p = text;;) {
        const char *q = strchr(p, '\x01'), *e = q ? strchr(q, '\x02') : NULL;
        int at = -1;
        if (!e) { if (*p || !n) { int k = tok_encode(t, p, ids + n, cap - n, special); if (k < 0) return k; n += k; } return n; }
        if (!parse_media_marker(q, e, &at)) {
            /* Untrusted/invalid control marker: encode as literal text up through q+1 and continue. */
            char *s = strndup(p, (size_t)(q - p + 1));
            if (!s) return -1;
            int k = tok_encode(t, s, ids + n, cap - n, special);
            free(s);
            if (k < 0) return k;
            n += k;
            p = q + 1;
            continue;
        }
        if (q > p) { char *s = strndup(p, (size_t)(q - p)); if (!s) return -1; int k = tok_encode(t, s, ids + n, cap - n, special); free(s); if (k < 0) return k; n += k; }
        if (at >= 0 && at < M.np) for (int i = 0; i < M.p[at].w * M.p[at].h; i++) { if (n >= cap) return -1; ids[n++] = MEDIA_ID + M.p[at].first + i; }
        p = e + 1;
    }
}
size_t media_base64(const char *s, size_t n, unsigned char **out) {
    unsigned char *o = malloc(n / 4 * 3 + 4);
    if (!o) { *out = NULL; return 0; }
    size_t k = 0; uint32_t v = 0; int b = 0;
    for (size_t i = 0; i < n; i++) { const char c = s[i]; const int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' || c == '-' ? 62 : c == '/' || c == '_' ? 63 : -1; if (d < 0) continue; v = v << 6 | (uint32_t)d; b += 6; if (b >= 8) { b -= 8; o[k++] = (unsigned char)(v >> b); } }
    *out = o; return k;
}
