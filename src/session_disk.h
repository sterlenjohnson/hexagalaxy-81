/* Conversations on disk (included by session.c). Off unless the server gets --cache-dir: the files hold
 * the text of the conversation as token ids. One file = the state after some prompt and the rows in front
 * of it; owner-only, written under another name first, checked with a sum over everything when read. */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#include "media.h"

#define SD_MAGIC 0x31764338646c6f66ull          /* "fold8Cv1" */
#define SD_MIN 64                               /* tokens: shorter prompts are read again faster than loaded */
typedef struct { uint64_t magic, model, sum; int32_t n, start; uint64_t state, rows; uint8_t zero[16]; } sd_head;     /* 64 bytes; then ids, state, rows at multiples of 64 */
struct sd_file { char name[40]; int n, start, *ids; int64_t bytes, used; };

static size_t up64(size_t n) { return (n + 63) & ~(size_t)63; }
static uint64_t mix(uint64_t h, const void *p, size_t n) {                     /* four lanes of multiply and rotate, about as fast as memory */
    const uint8_t *b = p; uint64_t l[4] = { h ^ 1, h ^ 2, h ^ 3, h ^ 4 }, w;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) for (int k = 0; k < 4; k++) { memcpy(&w, b + i + 8 * k, 8); l[k] = (l[k] ^ w) * 0x9e3779b97f4a7c15ull; l[k] = l[k] << 29 | l[k] >> 35; }
    for (; i < n; i++) l[0] = (l[0] ^ b[i]) * 0x100000001b3ull;
    for (int k = 0; k < 4; k++) { h = (h ^ l[k]) * 0xbf58476d1ce4e5b9ull; h ^= h >> 31; }
    return h ^ n;
}
static void sd_path(const session *s, const char *name, char *out, size_t cap) { snprintf(out, cap, "%s/%s", s->dir, name); }
static void sd_forget(session *s, int i, int unlink_it) {
    char p[1200]; if (unlink_it) { sd_path(s, s->file[i].name, p, sizeof p); unlink(p); }
    free(s->file[i].ids); s->file[i] = s->file[--s->n_file];
}
static int sd_valid(const session *s, const sd_head *h, int64_t bytes) {
    engine *e = s->e;
    return h->magic == SD_MAGIC && h->model == s->model && h->n >= SD_MIN && h->n < e->n_ctx && h->state == e->state(e, ST_SIZE, h->n, NULL) && h->rows == e->rows(e, ST_SIZE, 0, h->n, NULL) &&
           (uint64_t)bytes == sizeof *h + up64(sizeof(int) * (size_t)h->n) + up64(h->state) + h->rows;
}
static struct sd_file *sd_add(session *s) {
    struct sd_file *f = realloc(s->file, sizeof *f * (size_t)(s->n_file + 1)); if (!f) return NULL;
    s->file = f; f += s->n_file++; memset(f, 0, sizeof *f); return f;
}
/* model: a number that changes with the model file and everything that changes the layout */
int session_disk(session *s, const char *dir, int64_t max_bytes, uint64_t model) {
    engine *e = s->e; struct stat st;
    if (!e->state || !e->rows) return -1;
    if (mkdir(dir, 0700) && errno != EEXIST) { fprintf(stderr, "cache: cannot create %s: %s\n", dir, strerror(errno)); return -1; }
    if (lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != getuid()) { fprintf(stderr, "cache: %s is not a directory of this user\n", dir); return -1; }
    if (st.st_mode & 077) chmod(dir, 0700);
    s->dir = strdup(dir); s->max_bytes = max_bytes;
    const int probe = e->n_ctx > SD_MIN ? SD_MIN : 1;
    const uint64_t layout[4] = { (uint64_t)e->n_vocab, (uint64_t)e->spec, (uint64_t)e->state(e, ST_SIZE, probe, NULL), (uint64_t)e->rows(e, ST_SIZE, 0, probe, NULL) };
    s->model = mix(model, e->arch, strlen(e->arch)); s->model = mix(s->model, e->kv_type, strlen(e->kv_type)); s->model = mix(s->model, layout, sizeof layout);
    DIR *d = opendir(dir); if (!d) return -1;
    int other = 0; int64_t sum = 0;
    for (struct dirent *x; (x = readdir(d));) {
        const size_t l = strlen(x->d_name); char p[1200]; if (l < 5 || l >= sizeof s->file->name || strcmp(x->d_name + l - 4, ".f8c")) continue;
        sd_path(s, x->d_name, p, sizeof p); const int fd = open(p, O_RDONLY | O_NOFOLLOW | O_CLOEXEC); if (fd < 0) continue;
        sd_head h; int *ids = NULL; int ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && read(fd, &h, sizeof h) == (ssize_t)sizeof h;
        if (ok && h.magic == SD_MAGIC && h.model != s->model) { other++; close(fd); continue; }        /* another model's: left alone */
        const size_t ib = ok && sd_valid(s, &h, st.st_size) ? sizeof(int) * (size_t)h.n : 0;
        if (ib) ids = malloc(ib);
        struct sd_file *f = ids && read(fd, ids, ib) == (ssize_t)ib ? sd_add(s) : NULL; close(fd);
        if (!f) { free(ids); fprintf(stderr, "cache: removed damaged file %s\n", x->d_name); unlink(p); continue; }
        snprintf(f->name, sizeof f->name, "%s", x->d_name); f->n = h.n; f->start = h.start; f->ids = ids; f->bytes = st.st_size; f->used = st.st_mtime; sum += st.st_size;
    }
    closedir(d);
    fprintf(stderr, "cache: %s, %d conversations (%.0f MB of at most %.0f MB)", dir, s->n_file, sum * 1e-6, max_bytes * 1e-6); if (other) fprintf(stderr, ", %d of other models", other);
    fprintf(stderr, "\n"); return 0;
}
/* longest saved prompt that `ids` starts with; -1 = none */
static int sd_find(const session *s, const int *ids, int np) {
    int b = -1; for (int i = 0; i < s->n_file; i++) if (s->file[i].n <= np && (b < 0 || s->file[i].n > s->file[b].n) && !memcmp(s->file[i].ids, ids, sizeof(int) * (size_t)s->file[i].n)) b = i;
    return b;
}
/* rows into the model, the state into *buf. A file that does not add up is removed. */
static int sd_load(session *s, int i, void **buf, size_t *bytes) {
    char p[1200]; sd_path(s, s->file[i].name, p, sizeof p); struct stat st; int ok = 0; engine *e = s->e;
    const int fd = open(p, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd >= 0 && !fstat(fd, &st) && st.st_size > (off_t)sizeof(sd_head)) {
        char *m = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m != MAP_FAILED) {
            madvise(m, (size_t)st.st_size, MADV_SEQUENTIAL); sd_head h; memcpy(&h, m, sizeof h); const uint64_t sum = h.sum; h.sum = 0;
            if (sd_valid(s, &h, st.st_size) && h.n == s->file[i].n && mix(mix(1, &h, sizeof h), m + sizeof h, (size_t)st.st_size - sizeof h) == sum && !memcmp(m + sizeof h, s->file[i].ids, sizeof(int) * (size_t)h.n) && (*buf = malloc(h.state))) {
                const char *q = m + sizeof h + up64(sizeof(int) * (size_t)h.n); memcpy(*buf, q, h.state); *bytes = h.state;
                ok = e->rows(e, ST_LOAD, 0, h.n, (void *)(uintptr_t)(q + up64(h.state))) == h.rows;
                if (!ok) { free(*buf); *buf = NULL; *bytes = 0; session_drop(s); }
            }
            munmap(m, (size_t)st.st_size);
        }
    }
    if (fd >= 0) close(fd);
    if (ok) { utimensat(AT_FDCWD, p, NULL, 0); struct timespec t; clock_gettime(CLOCK_REALTIME, &t); s->file[i].used = t.tv_sec; }
    else { fprintf(stderr, "cache: %s is damaged, removed\n", s->file[i].name); sd_forget(s, i, 1); }
    return ok ? 0 : -1;
}
static void sd_save(session *s, const session_ck *k);
/* Save a prompt immediately when in-memory checkpoints are disabled.  The rows are still
 * those of this prompt here; waiting for session_flush would be too late. */
static void sd_save_now(session *s, int pos, int start) {
    engine *e = s->e; const size_t bytes = e->state(e, ST_SIZE, pos, NULL);
    if (!bytes) return;
    session_ck tmp = { .pos = pos, .start = start, .n = bytes };
    tmp.buf = malloc(bytes);
    if (!tmp.buf) return;
    if (e->state(e, ST_SAVE, pos, tmp.buf) == bytes) sd_save(s, &tmp);
    free(tmp.buf);
}
/* write checkpoint k; its rows must still be in the model */
static void sd_save(session *s, const session_ck *k) {
    engine *e = s->e; const size_t ib = sizeof(int) * (size_t)k->pos; const int n = k->pos; char p[1200], t[1210]; struct statvfs vf;
    if (n < SD_MIN) return;
    for (int i = 0; i < n; i++) if (s->ids[i] >= MEDIA_ID) return;             /* pictures are known only to this process */
    for (int i = 0; i < s->n_file; i++) if (s->file[i].n == n && !memcmp(s->file[i].ids, s->ids, ib)) return;
    sd_head h = { SD_MAGIC, s->model, 0, n, k->start, k->n, e->rows(e, ST_SIZE, 0, n, NULL), { 0 } };
    const size_t all = sizeof h + up64(ib) + up64(h.state) + h.rows;
    /* earlier prompts of the same conversation are not needed any more; then the oldest go */
    int64_t sum = (int64_t)all;
    for (int i = 0; i < s->n_file; i++) if (!s->file[i].start && s->file[i].n < n && !memcmp(s->file[i].ids, s->ids, sizeof(int) * (size_t)s->file[i].n)) sd_forget(s, i--, 1); else sum += s->file[i].bytes;
    while (sum > s->max_bytes && s->n_file) { int o = 0; for (int i = 1; i < s->n_file; i++) if (s->file[i].start != s->file[o].start ? s->file[o].start : s->file[i].used < s->file[o].used) o = i; sum -= s->file[o].bytes; sd_forget(s, o, 1); }
    if (sum > s->max_bytes) return;
    if (!statvfs(s->dir, &vf) && (uint64_t)vf.f_bavail * vf.f_frsize < all + (1ull << 30)) { fprintf(stderr, "cache: less than 1 GB would stay free, nothing saved\n"); return; }
    char name[40]; snprintf(name, sizeof name, "%016llx.f8c", (unsigned long long)mix(s->model, s->ids, ib)); sd_path(s, name, p, sizeof p); snprintf(t, sizeof t, "%s.new", p);
    unlink(t); const int fd = open(t, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600); if (fd < 0) return;
    char *m = MAP_FAILED; int ok = 0;
    if (!posix_fallocate(fd, 0, (off_t)all) && (m = mmap(NULL, all, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)) != MAP_FAILED) {
        char *q = m + sizeof h; memcpy(q, s->ids, ib); q += up64(ib); memcpy(q, k->buf, h.state); e->rows(e, ST_SAVE, 0, n, q + up64(h.state));
        h.sum = mix(mix(1, &h, sizeof h), m + sizeof h, all - sizeof h); memcpy(m, &h, sizeof h); munmap(m, all); ok = !rename(t, p);
    }
    close(fd); if (!ok) { unlink(t); return; }
    struct sd_file *f = sd_add(s); if (!f) return;
    f->ids = malloc(ib); if (!f->ids) { s->n_file--; return; }
    memcpy(f->ids, s->ids, ib); snprintf(f->name, sizeof f->name, "%s", name); f->n = n; f->start = k->start; f->bytes = (int64_t)all; struct timespec c; clock_gettime(CLOCK_REALTIME, &c); f->used = c.tv_sec;
}
/* save what is not on disk yet: the end of the system prompt and the end of the last prompt */
void session_flush(session *s) {
    if (!s->dir) return;
    const session_ck *last = NULL;
    for (int i = 0; i < SESSION_CKPTS; i++) { const session_ck *k = &s->ck[i]; if (!k->pos || k->pos > s->n) continue; if (k->start) sd_save(s, k); else if (!last || k->pos > last->pos) last = k; }
    if (last) sd_save(s, last);
}
