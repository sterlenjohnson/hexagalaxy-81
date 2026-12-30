/* Speech to text and sound labels. Both encoders are transformers over a mel spectrogram. */
#include "audio.h"
#include "enc.h"
#define MA_NO_DEVICE_IO
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#include "third_party/miniaudio/miniaudio.h"
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <errno.h>
#define SR 16000
#define AUD_MAX_SAMPLES (SR * 3600ULL) /* 60 minutes @ 16 kHz (~230 MiB f32) */
#define AUD_FF_TIMEOUT_S 60.0

/* ---- samples ---- */
static float *ma_read(ma_decoder *d, size_t *n) {
    size_t cap = SR * 30, k = 0; float *x = malloc(cap * 4);
    if (!x) { ma_decoder_uninit(d); *n = 0; return NULL; }
    for (;;) {
        if (k >= AUD_MAX_SAMPLES) break;
        if (cap - k < SR) {
            size_t ncap = cap * 2;
            if (ncap > AUD_MAX_SAMPLES + SR) ncap = (size_t)AUD_MAX_SAMPLES + SR;
            float *nx = realloc(x, ncap * 4);
            if (!nx) { free(x); ma_decoder_uninit(d); *n = 0; return NULL; }
            x = nx; cap = ncap;
        }
        ma_uint64 g = 0;
        ma_uint64 want = SR;
        if (AUD_MAX_SAMPLES - k < want) want = AUD_MAX_SAMPLES - k;
        ma_result r = ma_decoder_read_pcm_frames(d, x + k, want, &g);
        k += (size_t)g;
        if (r != MA_SUCCESS || !g) break;
    }
    ma_decoder_uninit(d); *n = k; return x;
}
/* other formats (AAC, Opus, video sound): ffmpeg when it is installed */
static float *ff_read(const char *path, size_t *n) {
    int p[2]; if (pipe(p)) return NULL;
    pid_t c = fork();
    if (c < 0) { close(p[0]); close(p[1]); return NULL; }
    if (!c) {
        dup2(p[1], 1); close(p[0]); close(p[1]);
        char src[1100];
        int sn = snprintf(src, sizeof src, "file:%s", path);
        if (sn < 0 || (size_t)sn >= sizeof src) _exit(126);
        /* Restrict protocols to local file/pipe to prevent SSRF via playlist/HLS demuxers. */
        execlp("ffmpeg", "ffmpeg", "-v", "error", "-nostdin",
               "-protocol_whitelist", "file,pipe",
               "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-", (char *)NULL);
        _exit(127);
    }
    close(p[1]);
    const size_t max_bytes = (size_t)AUD_MAX_SAMPLES * 4u;
    size_t cap = 1 << 20, k = 0; char *b = malloc(cap);
    if (!b) { close(p[0]); kill(c, SIGKILL); waitpid(c, NULL, 0); return NULL; }
    const double deadline = now() + AUD_FF_TIMEOUT_S;
    int killed = 0;
    for (;;) {
        double rem = deadline - now();
        if (rem <= 0) { kill(c, SIGKILL); killed = 1; break; }
        struct pollfd pf = { p[0], POLLIN, 0 };
        int ms = (int)(rem * 1000.0); if (ms < 1) ms = 1;
        int pr = poll(&pf, 1, ms);
        if (pr < 0) { if (errno == EINTR) continue; kill(c, SIGKILL); killed = 1; break; }
        if (pr == 0) { kill(c, SIGKILL); killed = 1; break; }
        if (k >= max_bytes) { kill(c, SIGKILL); killed = 1; break; }
        if (k == cap) {
            size_t ncap = cap * 2;
            if (ncap > max_bytes) ncap = max_bytes;
            char *nb = realloc(b, ncap);
            if (!nb) { free(b); close(p[0]); kill(c, SIGKILL); waitpid(c, NULL, 0); return NULL; }
            b = nb; cap = ncap;
        }
        size_t want = cap - k;
        if (want > max_bytes - k) want = max_bytes - k;
        ssize_t r = read(p[0], b + k, want);
        if (r < 0) { if (errno == EINTR) continue; kill(c, SIGKILL); killed = 1; break; }
        if (r == 0) break;
        k += (size_t)r;
    }
    close(p[0]); int st = 0; waitpid(c, &st, 0);
    if (killed || k < 400 * 4) {
        free(b);
        if (!killed && WIFEXITED(st) && WEXITSTATUS(st) == 127)
            fprintf(stderr, "this sound format needs ffmpeg (pkg install ffmpeg); WAV, MP3 and FLAC work without it\n");
        return NULL;
    }
    *n = k / 4; return (float *)(void *)b;
}
float *aud_load(const char *path, size_t *n) {
    ma_decoder_config c = ma_decoder_config_init(ma_format_f32, 1, SR); ma_decoder d; float *x = NULL; *n = 0;
    if (ma_decoder_init_file(path, &c, &d) == MA_SUCCESS) { x = ma_read(&d, n); if (*n) return x; free(x); }
    x = ff_read(path, n); if (!x) fprintf(stderr, "cannot read sound from %s\n", path); return x;
}
float *aud_load_mem(const unsigned char *b, size_t len, size_t *n) {
    ma_decoder_config c = ma_decoder_config_init(ma_format_f32, 1, SR); ma_decoder d; *n = 0;
    if (ma_decoder_init_memory(b, len, &c, &d) == MA_SUCCESS) { float *x = ma_read(&d, n); if (*n) return x; free(x); }
    const char *td = getenv("TMPDIR"); char t[512];
    int sn = snprintf(t, sizeof t, "%s/fold8-snd-XXXXXX", td ? td : "/tmp");
    if (sn < 0 || (size_t)sn >= sizeof t) return NULL;
    int fd = mkstemp(t); if (fd < 0) return NULL;
    size_t k = 0; int werr = 0;
    while (k < len) { ssize_t r = write(fd, b + k, len - k); if (r < 0) { if (errno == EINTR) continue; werr = 1; break; } if (r == 0) { werr = 1; break; } k += (size_t)r; }
    close(fd);
    float *x = werr ? NULL : ff_read(t, n);
    unlink(t); return x;
}

/* ---- spectrum: [T][mel] powers; win samples per frame, nf = transform length ---- */
typedef struct { const float *x; long n, start; int hop, win, nf, mel, kaldi; const float *w, *cs, *sn, *fb; float *out; } fjob;
static void frame_worker(void *a, int tid, int nt, int T) {
    fjob *j = a; const int B = j->nf / 2 + 1; float *f = enc_f((size_t)j->nf), *p = enc_f((size_t)B);
    for (int t = T * tid / nt; t < T * (tid + 1) / nt; t++) {
        const long s = j->start + (long)t * j->hop; memset(f, 0, 4 * (size_t)j->nf);
        for (int i = 0; i < j->win; i++) { long q = s + i; if (!j->kaldi && q < 0) q = -q; f[i] = q >= 0 && q < j->n ? j->x[q] : 0; }     /* Whisper mirrors the start */
        if (j->kaldi == 1) { double m = 0; for (int i = 0; i < j->win; i++) m += f[i]; for (int i = 0; i < j->win; i++) f[i] -= (float)(m / j->win); for (int i = j->win - 1; i > 0; i--) f[i] -= 0.97f * f[i - 1]; f[0] -= 0.97f * f[0]; }
        for (int i = 0; i < j->win; i++) f[i] *= j->w[i];
        for (int k = 0; k < B; k++) { const float c = dotf(f, j->cs + (size_t)k * j->nf, j->nf), q = dotf(f, j->sn + (size_t)k * j->nf, j->nf); p[k] = c * c + q * q; if (j->kaldi == 2) p[k] = sqrtf(p[k]); }
        for (int m = 0; m < j->mel; m++) j->out[(size_t)t * j->mel + m] = dotf(p, j->fb + (size_t)m * B, B);
    }
    free(f); free(p);
}
static double mel_htk(double f) { return 1127.0 * log(1 + f / 700.0); }
static double mel_sl(double f) { return f < 1000 ? f * 3 / 200 : 15 + 27 * log(f / 1000) / log(6.4); }
static double mel_sl_inv(double m) { return m < 15 ? m * 200 / 3 : 1000 * exp((m - 15) * log(6.4) / 27); }
static float *mel_power(enc *e, const float *x, long n, long start, int T, int win, int nf, int mel, int kaldi) {
    const int B = nf / 2 + 1; float *w = enc_f((size_t)win), *cs = enc_f((size_t)B * nf), *sn = enc_f((size_t)B * nf), *fb = enc_f((size_t)mel * B); memset(fb, 0, 4 * (size_t)mel * B);
    for (int i = 0; i < win; i++) w[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * i / (kaldi == 1 ? win - 1 : win)));
    for (int k = 0; k < B; k++) for (int i = 0; i < nf; i++) { const double a = 2 * M_PI * (double)((long)k * i % nf) / nf; cs[(size_t)k * nf + i] = (float)cos(a); sn[(size_t)k * nf + i] = (float)sin(a); }
    if (kaldi == 2) {   /* Gemma: HTK scale, triangles in Hz, magnitudes */
        const double d = mel_htk(SR / 2.0) / (mel + 1);
        for (int m = 0; m < mel; m++) { const double a = 700 * (exp(m * d / 1127) - 1), b = 700 * (exp((m + 1) * d / 1127) - 1), c = 700 * (exp((m + 2) * d / 1127) - 1); for (int k = 0; k < B; k++) { const double f = (double)k * SR / nf, u = (f - a) / (b - a), v = (c - f) / (c - b), r = u < v ? u : v; if (r > 0) fb[(size_t)m * B + k] = (float)r; } }
    } else if (kaldi) {   /* triangles on the mel axis, 20 Hz to 8 kHz */
        const double lo = mel_htk(20), hi = mel_htk(SR / 2.0), d = (hi - lo) / (mel + 1);
        for (int m = 0; m < mel; m++) for (int k = 0; k < nf / 2; k++) { const double q = mel_htk((double)k * SR / nf), u = (q - lo - m * d) / d, v = (lo + (m + 2) * d - q) / d, r = u < v ? u : v; if (r > 0) fb[(size_t)m * B + k] = (float)r; }
    } else {       /* Slaney's scale and area normalization */
        const double hi = mel_sl(SR / 2.0) / (mel + 1);
        for (int m = 0; m < mel; m++) { const double a = mel_sl_inv(m * hi), b = mel_sl_inv((m + 1) * hi), c = mel_sl_inv((m + 2) * hi); for (int k = 0; k < B; k++) { const double f = (double)k * SR / nf, u = (f - a) / (b - a), v = (c - f) / (c - b), r = u < v ? u : v; if (r > 0) fb[(size_t)m * B + k] = (float)(r * 2 / (c - a)); } }
    }
    float *o = enc_f((size_t)T * mel); fjob j = { x, n, start, 160, win, nf, mel, kaldi, w, cs, sn, fb, o }; pool_run(e->pool, frame_worker, &j, T); free(w); free(cs); free(sn); free(fb); return o;
}

float *aud_mel_gemma(enc *e, const float *x, size_t n, int mel, int *T) {
    if (n < 161) return NULL;
    *T = (int)((n + 160 - 321) / 160 + 1); float *m = mel_power(e, x, (long)n, -160, *T, 320, 512, mel, 2);
    for (size_t i = 0; i < (size_t)*T * mel; i++) m[i] = logf(m[i] > 1e-3f ? m[i] : 1e-3f);
    return m;
}

/* ---- weights ---- */
static const void *gt(gguf_file *g, const char *n, uint32_t ty, int need, gguf_tensor **o) { gguf_tensor *t = gguf_find(g, n); if (!t || (ty != 99 && t->type != ty)) { if (!need && !t) return NULL; fprintf(stderr, "sound model: missing or unexpected %s\n", n); exit(1); } if (o) *o = t; return t->data; }
static emat gm(gguf_file *g, const char *p) { char b[128]; gguf_tensor *t; snprintf(b, sizeof b, "%s.weight", p); gt(g, b, 99, 1, &t); snprintf(b, sizeof b, "%s.bias", p); return (emat){ t->type, t->data, (int)t->dims[0], (int)t->dims[1], gt(g, b, Q4_T_F32, 0, NULL) }; }
typedef struct { const float *w, *b; } norm;
static norm gn(gguf_file *g, const char *p) { char b[128]; snprintf(b, sizeof b, "%s.weight", p); const float *w = gt(g, b, Q4_T_F32, 1, NULL); snprintf(b, sizeof b, "%s.bias", p); return (norm){ w, gt(g, b, Q4_T_F32, 1, NULL) }; }
typedef struct { emat q, k, v, o; norm n; } attn;
typedef struct { attn self, cross; emat up, down; norm n; } tlayer;
/* one encoder layer (norm first) over x [T][E]; y, q, f are scratch */
static void enc_layer(enc *e, const tlayer *l, float *x, float *y, float *q, float *f, int T, int E, int H, float eps) {
    const size_t TE = (size_t)T * E, F = (size_t)l->up.n_out;
    enc_rows(e, ENC_NORM, y, x, l->self.n.w, l->self.n.b, T, E, eps); enc_mul(e, &l->self.q, y, T, q, (size_t)E); enc_mul(e, &l->self.k, y, T, q + TE, (size_t)E); enc_mul(e, &l->self.v, y, T, q + 2 * TE, (size_t)E);
    enc_attn(e, q, q + TE, q + 2 * TE, T, T, H, E / H, 0, NULL, f); enc_mul(e, &l->self.o, f, T, y, (size_t)E); enc_rows(e, ENC_ADD, x, y, NULL, NULL, T, E, 0);
    enc_rows(e, ENC_NORM, y, x, l->n.w, l->n.b, T, E, eps); enc_mul(e, &l->up, y, T, f, F); enc_rows(e, ENC_GELU_ERF, f, f, NULL, NULL, T, (int)F, 0); enc_mul(e, &l->down, f, T, y, (size_t)E); enc_rows(e, ENC_ADD, x, y, NULL, NULL, T, E, 0);
}

/* ---- Whisper ---- */
enum { EOT = 50257, SOT = 50258, LANG0 = 50259 };
struct whisper { gguf_file g; enc e; int E, H, L, D, mel, V, C, nlang, transcribe, nospeech, notime, t0; tlayer *enc, *dec; emat c1, c2, emb; const uint8_t *pe, *pd; uint32_t pet, pdt; norm ne, nd; char **tok; const int *sup, *bsup; int nsup, nbsup; float *ck, *cv, *sk, *sv, *logits; };
whisper *whi_load(const char *path, int threads) {
    whisper *w = calloc(1, sizeof *w); gguf_file *g = &w->g; if (gguf_open(g, path)) { fprintf(stderr, "cannot open %s\n", path); free(w); return NULL; }
    if (strcmp(gguf_str(g, "general.architecture", ""), "whisper")) { fprintf(stderr, "%s is not a speech model\n", path); gguf_close(g); free(w); return NULL; }
#define U(k) (int)gguf_u64(g, "whisper." k, 0)
    w->E = U("d_model"); w->L = U("encoder_layers"); w->D = U("decoder_layers"); w->H = U("encoder_attention_heads"); w->mel = U("num_mel_bins"); w->V = U("vocab_size"); w->C = U("max_target_positions");
    /* the control tokens follow the languages; v3 has one language more than v2 */
    w->nlang = w->V - 51865 + 99; w->transcribe = LANG0 + w->nlang + 1; w->nospeech = w->transcribe + 3; w->notime = w->nospeech + 1; w->t0 = w->notime + 1;
    gguf_kv *kt = gguf_find_kv(g, "whisper.tokens");
    gguf_kv *ks = gguf_find_kv(g, "whisper.suppress");
    gguf_kv *kb = gguf_find_kv(g, "whisper.begin_suppress");
    if (w->E <= 0 || w->E > 2048 || w->H <= 0 || w->E % w->H != 0 ||
        w->L <= 0 || w->L > 128 || w->D <= 0 || w->D > 128 ||
        w->mel <= 0 || w->mel > 1024 || w->C <= 4 || w->C > 4096 ||
        w->nlang <= 0 || w->t0 <= SOT || w->V <= w->t0 ||
        !kt || kt->type != 9 || kt->etype != 8 || kt->n < (uint64_t)w->V ||
        !ks || ks->type != 9 || (ks->etype != 4 && ks->etype != 5) ||
        !kb || kb->type != 9 || (kb->etype != 4 && kb->etype != 5)) {
        fprintf(stderr, "%s: invalid whisper metadata\n", path);
        gguf_close(g); free(w); return NULL;
    }
    enc_init(&w->e, threads);
    w->tok = kt->data; w->sup = ks->data; w->nsup = (int)ks->n; w->bsup = kb->data; w->nbsup = (int)kb->n;
    w->enc = calloc((size_t)w->L, sizeof(tlayer)); w->dec = calloc((size_t)w->D, sizeof(tlayer)); char b[128];
    if (!w->enc || !w->dec) { whi_free(w); return NULL; }
#define P(s) (snprintf(b, sizeof b, "%s.layers.%d." s, d ? "decoder" : "encoder", i), b)
    for (int d = 0; d < 2; d++) for (int i = 0; i < (d ? w->D : w->L); i++) {
        tlayer *l = d ? &w->dec[i] : &w->enc[i]; l->self = (attn){ gm(g, P("self_attn.q_proj")), gm(g, P("self_attn.k_proj")), gm(g, P("self_attn.v_proj")), gm(g, P("self_attn.out_proj")), gn(g, P("self_attn_layer_norm")) };
        if (d) l->cross = (attn){ gm(g, P("encoder_attn.q_proj")), gm(g, P("encoder_attn.k_proj")), gm(g, P("encoder_attn.v_proj")), gm(g, P("encoder_attn.out_proj")), gn(g, P("encoder_attn_layer_norm")) };
        l->up = gm(g, P("fc1")); l->down = gm(g, P("fc2")); l->n = gn(g, P("final_layer_norm"));
    }
    w->c1 = gm(g, "encoder.conv1"); w->c2 = gm(g, "encoder.conv2"); w->emb = gm(g, "decoder.embed_tokens"); w->ne = gn(g, "encoder.layer_norm"); w->nd = gn(g, "decoder.layer_norm"); gguf_tensor *t;
    w->pe = gt(g, "encoder.embed_positions.weight", 99, 1, &t); w->pet = t->type; w->pd = gt(g, "decoder.embed_positions.weight", 99, 1, &t); w->pdt = t->type;
    const size_t E = (size_t)w->E; w->ck = enc_f((size_t)w->D * 1500 * E); w->cv = enc_f((size_t)w->D * 1500 * E); w->sk = enc_f((size_t)w->D * (size_t)w->C * E); w->sv = enc_f((size_t)w->D * (size_t)w->C * E); w->logits = enc_f((size_t)w->V); return w;
}
void whi_free(whisper *w) { if (!w) return; enc_free(&w->e); free(w->enc); free(w->dec); free(w->ck); free(w->cv); free(w->sk); free(w->sv); free(w->logits); gguf_close(&w->g); free(w); }
/* [T][C] -> rows [T/stride][C*3]: the input of a width-3 convolution, channel by channel */
static float *conv3(const float *x, int T, int C, int stride) { float *o = enc_f((size_t)(T / stride) * C * 3); for (int t = 0; t < T / stride; t++) for (int k = 0; k < 3; k++) { const int s = t * stride + k - 1; for (int c = 0; c < C; c++) o[((size_t)t * C + c) * 3 + k] = s >= 0 && s < T ? x[(size_t)s * C + c] : 0; } return o; }
/* heads apart, positions together: [S][E] -> [H][S][hd] */
static void split(const float *x, float *o, int S, int E, int H) { const int hd = E / H; for (int h = 0; h < H; h++) for (int s = 0; s < S; s++) memcpy(o + ((size_t)h * S + s) * hd, x + (size_t)s * E + (size_t)h * hd, 4 * (size_t)hd); }
static void whi_encode(whisper *w, const float *mel) {   /* mel [3000][mel] */
    const int E = w->E, T = 1500; float *a = conv3(mel, 3000, w->mel, 1), *b = enc_f((size_t)3000 * E); enc_mul(&w->e, &w->c1, a, 3000, b, (size_t)E); free(a); enc_rows(&w->e, ENC_GELU_ERF, b, b, NULL, NULL, 3000, E, 0);
    a = conv3(b, 3000, E, 2); float *x = enc_f((size_t)T * E); enc_mul(&w->e, &w->c2, a, T, x, (size_t)E); free(a); free(b); enc_rows(&w->e, ENC_GELU_ERF, x, x, NULL, NULL, T, E, 0);
    float *r = enc_f((size_t)E); const size_t rb = q4_row_bytes(w->pet, (uint64_t)E); for (int t = 0; t < T; t++) { q4_dequant_row(w->pet, w->pe + (size_t)t * rb, r, (uint64_t)E); for (int i = 0; i < E; i++) x[(size_t)t * E + i] += r[i]; } free(r);
    float *y = enc_f((size_t)T * E), *q = enc_f((size_t)T * 3 * E), *f = enc_f((size_t)T * w->enc[0].up.n_out);
    for (int i = 0; i < w->L; i++) enc_layer(&w->e, &w->enc[i], x, y, q, f, T, E, w->H, 1e-5f);
    enc_rows(&w->e, ENC_NORM, x, x, w->ne.w, w->ne.b, T, E, 1e-5f);
    for (int i = 0; i < w->D; i++) { const size_t o = (size_t)i * T * E; enc_mul(&w->e, &w->dec[i].cross.k, x, T, y, (size_t)E); split(y, w->ck + o, T, E, w->H); enc_mul(&w->e, &w->dec[i].cross.v, x, T, y, (size_t)E); split(y, w->cv + o, T, E, w->H); }
    free(x); free(y); free(q); free(f);
}
/* one query over keys and values [H][stride][hd], S of them valid */
typedef struct { const float *q, *k, *v; int S, stride, H, hd; float *o; } ajob;
static void a1_worker(void *a, int tid, int nt, int H) {
    ajob *j = a; const int hd = j->hd; float *s = enc_f((size_t)j->S + 4); const float sc = 1.0f / sqrtf((float)hd);
    for (int h = H * tid / nt; h < H * (tid + 1) / nt; h++) {
        const float *k = j->k + (size_t)h * j->stride * hd, *v = j->v + (size_t)h * j->stride * hd; float *o = j->o + (size_t)h * hd;
        for (int i = 0; i < j->S; i++) s[i] = sc * dotf(j->q + (size_t)h * hd, k + (size_t)i * hd, hd);
        enc_softmax(s, j->S); memset(o, 0, 4 * (size_t)hd);
        for (int i = 0; i < j->S; i++) { const float32x4_t c = vdupq_n_f32(s[i]); const float *u = v + (size_t)i * hd; for (int d = 0; d < hd; d += 4) vst1q_f32(o + d, vfmaq_f32(vld1q_f32(o + d), c, vld1q_f32(u + d))); }
    }
    free(s);
}
static void whi_step(whisper *w, int id, int pos) {   /* logits after token id */
    const int E = w->E, H = w->H, hd = E / H, C = w->C; enc *e = &w->e; float x[2048], y[2048], q[2048], o[2048]; float *f = enc_f((size_t)w->dec[0].up.n_out);
    q4_dequant_row(w->emb.type, w->emb.w + (size_t)id * q4_row_bytes(w->emb.type, (uint64_t)E), x, (uint64_t)E); q4_dequant_row(w->pdt, w->pd + (size_t)pos * q4_row_bytes(w->pdt, (uint64_t)E), y, (uint64_t)E); for (int i = 0; i < E; i++) x[i] += y[i];
#define NM(n) enc_rows(e, ENC_NORM, y, x, (n).w, (n).b, 1, E, 1e-5f)
#define ADD for (int i = 0; i < E; i++) x[i] += y[i]
    for (int l = 0; l < w->D; l++) {
        const tlayer *L = &w->dec[l]; float *sk = w->sk + (size_t)l * C * E, *sv = w->sv + (size_t)l * C * E; NM(L->self.n); enc_mul(e, &L->self.q, y, 1, q, (size_t)E);
        enc_mul(e, &L->self.k, y, 1, o, (size_t)E); for (int h = 0; h < H; h++) memcpy(sk + ((size_t)h * C + pos) * hd, o + (size_t)h * hd, 4 * (size_t)hd);
        enc_mul(e, &L->self.v, y, 1, o, (size_t)E); for (int h = 0; h < H; h++) memcpy(sv + ((size_t)h * C + pos) * hd, o + (size_t)h * hd, 4 * (size_t)hd);
        ajob j = { q, sk, sv, pos + 1, C, H, hd, o }; pool_run(e->pool, a1_worker, &j, H); enc_mul(e, &L->self.o, o, 1, y, (size_t)E); ADD;
        NM(L->cross.n); enc_mul(e, &L->cross.q, y, 1, q, (size_t)E); j = (ajob){ q, w->ck + (size_t)l * 1500 * E, w->cv + (size_t)l * 1500 * E, 1500, 1500, H, hd, o }; pool_run(e->pool, a1_worker, &j, H); enc_mul(e, &L->cross.o, o, 1, y, (size_t)E); ADD;
        NM(L->n); enc_mul(e, &L->up, y, 1, f, (size_t)L->up.n_out); enc_rows(e, ENC_GELU_ERF, f, f, NULL, NULL, 1, L->up.n_out, 0); enc_mul(e, &L->down, f, 1, y, (size_t)E); ADD;
    }
    NM(w->nd); enc_mul(e, &w->emb, y, 1, w->logits, (size_t)w->V); free(f);
}
static double lse(const float *l, int a, int b) { float m = -INFINITY; for (int i = a; i < b; i++) if (l[i] > m) m = l[i]; if (m == -INFINITY) return m; double s = 0; for (int i = a; i < b; i++) s += exp((double)l[i] - m); return m + log(s); }
/* Write one window. Timestamps come in pairs around segments, never go back, and are chosen when
 * together they are more likely than any single word. Returns the token count. */
static int whi_window(whisper *w, int lang, int *out, double *avg, double *nosp, int times) {
    const int V = w->V, t0 = w->t0; float *l = w->logits; int pre[4] = { SOT, lang, w->transcribe, w->notime }, np = times ? 3 : 4, n = 0, last = -1; double sum = 0;
    for (int i = 0; i < np; i++) { whi_step(w, pre[i], i); if (!i) *nosp = exp(l[w->nospeech] - lse(l, 0, V)); }
    for (; np + n < w->C - 1 && n < 224;) {
        for (int i = 0; i < w->nsup; i++) { int id = w->sup[i]; if (id >= 0 && id < V) l[id] = -INFINITY; }
        for (int i = SOT; i < t0 && i < V; i++) l[i] = -INFINITY;
        if (!n) for (int i = 0; i < w->nbsup; i++) { int id = w->bsup[i]; if (id >= 0 && id < V) l[id] = -INFINITY; }
        if (times) {
            const int a = n > 0 && out[n - 1] >= t0, b = n < 2 || out[n - 2] >= t0;
            if (a) { if (b) for (int i = t0; i < V; i++) l[i] = -INFINITY; else for (int i = 0; i < EOT; i++) l[i] = -INFINITY; }
            if (last >= 0) for (int i = t0; i < last + (a && !b ? 0 : 1) && i < V; i++) l[i] = -INFINITY;
            if (!n) { for (int i = 0; i < t0; i++) l[i] = -INFINITY; for (int i = t0 + 51; i < V; i++) l[i] = -INFINITY; }
            else { float m = -INFINITY; for (int i = 0; i < t0; i++) if (l[i] > m) m = l[i]; if (lse(l, t0, V) > m) for (int i = 0; i < t0; i++) l[i] = -INFINITY; }
        } else for (int i = t0; i < V; i++) l[i] = -INFINITY;
        int k = 0; for (int i = 1; i < V; i++) if (l[i] > l[k]) k = i;
        sum += l[k] - lse(l, 0, V); if (k == EOT) break; if (k >= t0) last = k;
        out[n++] = k; int rep = 0; for (int p = 1; p <= 12 && !rep; p++) if (n >= 5 * p + 10) { int i = 0; while (i < 4 * p + 10 && out[n - 1 - i] == out[n - 1 - i - p]) i++; if (i == 4 * p + 10) rep = 1; }
        if (rep) { *avg = -9; return n; }                       /* stuck in a loop */
        whi_step(w, k, np + n - 1);
    }
    *avg = sum / (n + 1); return n;
}
static void put(char **s, size_t *n, size_t *cap, const char *t) { const size_t k = strlen(t); if (*n + k + 1 > *cap) *s = realloc(*s, *cap = 2 * (*n + k + 1)); memcpy(*s + *n, t, k + 1); *n += k; }
char *whi_run(whisper *w, const float *x, size_t n, const char *lg, int times) {
    double t = now(), te = 0; size_t k = 0, cap = 256; char *s = malloc(cap); s[0] = 0; int lang = -1, out[256], tot = 0;
    if (lg) for (int i = 0; i < w->nlang; i++) { char b[16]; snprintf(b, sizeof b, "<|%s|>", lg); if (!strcmp(w->tok[LANG0 + i], b)) lang = LANG0 + i; }
    for (size_t at = 0; at + 1600 < n;) {
        /* 3000 frames of 10 ms from here on; past the end is silence */
        const long len = (long)(n - at) < SR * 30L ? (long)(n - at) : SR * 30L; float *m = mel_power(&w->e, x + at, len, -200, 3000, 400, 400, w->mel, 0), mx = -1e9f; const size_t N = (size_t)3000 * w->mel;
        for (size_t i = 0; i < N; i++) { m[i] = log10f(m[i] > 1e-10f ? m[i] : 1e-10f); if (m[i] > mx) mx = m[i]; }
        for (size_t i = 0; i < N; i++) m[i] = ((m[i] > mx - 8 ? m[i] : mx - 8) + 4) / 4;
        enc_prof = envi("FOLD8_ENC_PROF", 0); double a = now(); whi_encode(w, m); te += now() - a; free(m); if (envi("FOLD8_ENC_PROF", 0)) fprintf(stderr, "[encoder: products %.2f, attention %.2f (prepare %.2f, scores %.2f, softmax %.2f, pack %.2f, values %.2f), rows %.2f s]\n", w->e.t[0], w->e.t[1], enc_pt[0], enc_pt[1], enc_pt[2], enc_pt[3], enc_pt[4], w->e.t[2]);
        if (lang < 0) { whi_step(w, SOT, 0); lang = LANG0; for (int i = LANG0; i < LANG0 + w->nlang; i++) if (w->logits[i] > w->logits[lang]) lang = i; }
        double avg, ns; int c = whi_window(w, lang, out, &avg, &ns, 1); if (avg < -2) { c = whi_window(w, lang, out, &avg, &ns, 0); if (avg < -2) c = 0; }
        tot += c; size_t step = SR * 30; if (ns > 0.6 && avg < -1) c = 0;
        if (c >= 2 && out[c - 1] >= w->t0 && out[c - 2] >= w->t0 && out[c - 1] > w->t0) step = (size_t)(out[c - 1] - w->t0) * 320;
        for (int i = 0; i < c; i++) {
            if (out[i] < EOT) put(&s, &k, &cap, w->tok[out[i]]);
            else if (times && out[i] >= w->t0 && i + 1 < c && out[i + 1] < EOT) { char b[32]; const int sec = (int)(at / SR) + (out[i] - w->t0) / 50; snprintf(b, sizeof b, "%s[%d:%02d]", k ? "\n" : "", sec / 60, sec % 60); put(&s, &k, &cap, b); }
        }
        at += step;
    }
    const char *z = s; while (*z == ' ') z++; memmove(s, z, strlen(z) + 1); madvise(w->g.map, w->g.size, MADV_DONTNEED);
    fprintf(stderr, "[speech: %.1f s of sound in %.2f s (encoder %.2f s, %d tokens), language %s]\n", (double)n / SR, now() - t, te, tot, lang >= 0 ? w->tok[lang] : "?"); return s;
}

/* ---- sound labels ---- */
struct sounds { gguf_file g; enc e; int E, H, L, mel, T, sf, st, ps, nl; tlayer *l; emat patch, head; const uint8_t *pos; uint32_t post; const uint8_t *cls, *dist; norm n, hn; char **lab; };
sounds *snd_load(const char *path, int threads) {
    sounds *s = calloc(1, sizeof *s); gguf_file *g = &s->g; if (gguf_open(g, path)) { fprintf(stderr, "cannot open %s\n", path); free(s); return NULL; }
    if (strcmp(gguf_str(g, "general.architecture", ""), "ast")) { fprintf(stderr, "%s is not a sound label model\n", path); gguf_close(g); free(s); return NULL; }
#undef U
#define U(k) (int)gguf_u64(g, "ast." k, 0)
    s->E = U("hidden_size"); s->L = U("num_hidden_layers"); s->H = U("num_attention_heads"); s->mel = U("num_mel_bins"); s->T = U("max_length"); s->sf = U("frequency_stride"); s->st = U("time_stride"); s->ps = U("patch_size");
    gguf_kv *k = gguf_find_kv(g, "ast.labels");
    if (s->E <= 0 || s->E > 4096 || s->H <= 0 || s->E % s->H != 0 ||
        s->L <= 0 || s->L > 128 || s->sf <= 0 || s->st <= 0 || s->ps <= 0 ||
        s->mel < s->ps || s->T < s->ps || !k || k->type != 9 || k->etype != 8 || k->n == 0) {
        fprintf(stderr, "%s: invalid ast metadata\n", path);
        gguf_close(g); free(s); return NULL;
    }
    enc_init(&s->e, threads);
    s->lab = k->data; s->nl = (int)k->n; s->l = calloc((size_t)s->L, sizeof(tlayer)); char b[128];
    if (!s->l) { snd_free(s); return NULL; }
#undef P
#define P(q) (snprintf(b, sizeof b, "encoder.layer.%d." q, i), b)
    for (int i = 0; i < s->L; i++) { tlayer *l = &s->l[i]; l->self = (attn){ gm(g, P("attention.attention.query")), gm(g, P("attention.attention.key")), gm(g, P("attention.attention.value")), gm(g, P("attention.output.dense")), gn(g, P("layernorm_before")) }; l->up = gm(g, P("intermediate.dense")); l->down = gm(g, P("output.dense")); l->n = gn(g, P("layernorm_after")); }
    gguf_tensor *t; s->patch = gm(g, "embeddings.patch_embeddings.projection"); s->pos = gt(g, "embeddings.position_embeddings", 99, 1, &t); s->post = t->type; s->cls = gt(g, "embeddings.cls_token", s->post, 1, NULL); s->dist = gt(g, "embeddings.distillation_token", s->post, 1, NULL); s->n = gn(g, "layernorm"); s->hn = gn(g, "classifier.layernorm"); s->head = gm(g, "classifier.dense"); return s;
}
void snd_free(sounds *s) { if (!s) return; enc_free(&s->e); free(s->l); gguf_close(&s->g); free(s); }
static void snd_window(sounds *s, const float *x, long n, float *prob) {
    const int E = s->E, ps = s->ps, nf = (s->mel - ps) / s->sf + 1, nt = (s->T - ps) / s->st + 1, N = nf * nt, T = N + 2; int fr = (int)((n - 400) / 160 + 1); if (fr > s->T) fr = s->T;
    float *m = mel_power(&s->e, x, n, 0, fr, 400, 512, s->mel, 1), *v = enc_f((size_t)s->T * s->mel);
    for (size_t i = 0; i < (size_t)s->T * s->mel; i++) { const float q = i < (size_t)fr * s->mel ? logf(m[i] > 1.1920929e-7f ? m[i] : 1.1920929e-7f) : 0; v[i] = (q + 4.2677393f) / (2 * 4.5689974f); }
    float *p = enc_f((size_t)N * ps * ps), *a = enc_f((size_t)T * E), *y = enc_f((size_t)T * E), *q = enc_f((size_t)T * 3 * E), *f = enc_f((size_t)T * s->l[0].up.n_out);
    for (int i = 0; i < nf; i++) for (int j = 0; j < nt; j++) for (int u = 0; u < ps; u++) for (int w = 0; w < ps; w++) p[((size_t)(i * nt + j) * ps + u) * ps + w] = v[(size_t)(j * s->st + w) * s->mel + (size_t)(i * s->sf + u)];
    enc_mul(&s->e, &s->patch, p, N, a + 2 * (size_t)E, (size_t)E); q4_dequant_row(s->post, s->cls, a, (uint64_t)E); q4_dequant_row(s->post, s->dist, a + E, (uint64_t)E); const size_t rb = q4_row_bytes(s->post, (uint64_t)E);
    for (int t = 0; t < T; t++) { q4_dequant_row(s->post, s->pos + (size_t)t * rb, y, (uint64_t)E); for (int i = 0; i < E; i++) a[(size_t)t * E + i] += y[i]; }
    for (int i = 0; i < s->L; i++) enc_layer(&s->e, &s->l[i], a, y, q, f, T, E, s->H, 1e-12f);
    enc_rows(&s->e, ENC_NORM, a, a, s->n.w, s->n.b, 2, E, 1e-12f); for (int i = 0; i < E; i++) a[i] = 0.5f * (a[i] + a[E + i]);
    enc_rows(&s->e, ENC_NORM, a, a, s->hn.w, s->hn.b, 1, E, 1e-12f); enc_mul(&s->e, &s->head, a, 1, prob, (size_t)s->nl); for (int i = 0; i < s->nl; i++) prob[i] = 1 / (1 + expf(-prob[i]));
    free(m); free(v); free(p); free(a); free(y); free(q); free(f);
}
char *snd_run(sounds *s, const float *x, size_t n) {
    double t = now(); const size_t W = (size_t)(s->T - 1) * 160 + 400; float *pr = enc_f((size_t)s->nl); size_t k = 0, cap = 256; char *r = malloc(cap), b[160]; r[0] = 0;
    for (size_t at = 0; at + 1600 < n && (at == 0 || n - at >= SR); at += W) {
        const size_t l = n - at < W ? n - at : W; snd_window(s, x + at, (long)l, pr);
        if (n > W) { snprintf(b, sizeof b, "%s[%zu:%02zu] ", k ? "\n" : "", at / SR / 60, at / SR % 60); put(&r, &k, &cap, b); }
        for (int c = 0; c < 6; c++) { int m = 0; for (int i = 1; i < s->nl; i++) if (pr[i] > pr[m]) m = i; if (pr[m] < (c ? 0.10f : 0.03f)) break; snprintf(b, sizeof b, "%s%s %.0f%%", c ? ", " : "", s->lab[m], 100 * pr[m]); put(&r, &k, &cap, b); pr[m] = -1; }
    }
    free(pr); madvise(s->g.map, s->g.size, MADV_DONTNEED); fprintf(stderr, "[sound labels: %.1f s of sound in %.2f s]\n", (double)n / SR, now() - t); return r;
}
#ifdef AUD_TEST
int main(int c, char **a) {
    size_t n; float *x = aud_load(a[3], &n); if (!x) return 1; int th = c > 4 ? atoi(a[4]) : 6;
    if (strcmp(a[1], "-")) { whisper *w = whi_load(a[1], th); if (!w) return 1; printf("%s\n", whi_run(w, x, n, NULL, n > SR * 30)); }
    if (strcmp(a[2], "-")) { sounds *s = snd_load(a[2], th); if (!s) return 1; printf("%s\n", snd_run(s, x, n)); }
    return 0;
}
#endif
