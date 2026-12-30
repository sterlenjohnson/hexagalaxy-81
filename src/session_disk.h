/* Conversations on disk (included by session.c). Off unless the server gets --cache-dir: the files hold
 * the text of the conversation as token ids. One file = the state after some prompt and the rows in front
 * of it; owner-only, written under another name first, checked with a sum over everything when read. */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#include "media.h"

#define SD_MAGIC 0x31764338646c6f66ull          /* "fold8Cv1" */
#define SD_MIN 64                               /* tokens: shorter prompts are read again faster than loaded */
typedef struct { uint64_t magic, model, sum; int32_t n, start; uint64_t state, rows; uint8_t zero[16]; } sd_head;     /* 64 bytes; then ids, state, rows at multiples of 64 */
struct sd_file { char name[40]; int n, start, *ids; int64_t bytes, used; unsigned skip; };
enum { SD_DROP_REPLACE = 2 };
typedef struct { size_t ids, state, rows, state_at, rows_at, all; } sd_layout;

static int sd_size_from_u64(uint64_t n, size_t *out) {
    const size_t v = (size_t)n;
    if ((uint64_t)v != n) return -1;
    *out = v;
    return 0;
}
static int sd_u64_from_size(size_t n, uint64_t *out) {
    const uint64_t v = (uint64_t)n;
    if ((size_t)v != n) return -1;
    *out = v;
    return 0;
}
static int up64(size_t n, size_t *out) {
    if (n > SIZE_MAX - 63) return -1;
    *out = (n + 63) & ~(size_t)63;
    return 0;
}
static int sd_add_size(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) return -1;
    *out = a + b;
    return 0;
}
static int sd_ids_bytes(int n, size_t *out) {
    if (n < 0 || (size_t)n > SIZE_MAX / sizeof(int)) return -1;
    *out = (size_t)n * sizeof(int);
    return 0;
}
static int sd_off_size(size_t n, off_t *out) {
    const off_t v = (off_t)n;
    if (v < 0 || (size_t)v != n) return -1;
    *out = v;
    return 0;
}
static int sd_make_layout(const sd_head *h, sd_layout *l) {
    sd_layout t; size_t ids64, state64;
    if (!h || !l || sd_ids_bytes(h->n, &t.ids) || sd_size_from_u64(h->state, &t.state) ||
        sd_size_from_u64(h->rows, &t.rows) || up64(t.ids, &ids64) || up64(t.state, &state64) ||
        sd_add_size(sizeof *h, ids64, &t.state_at) || sd_add_size(t.state_at, state64, &t.rows_at) ||
        sd_add_size(t.rows_at, t.rows, &t.all)) return -1;
    *l = t;
    return 0;
}
static uint64_t mix(uint64_t h, const void *p, size_t n) {                     /* four lanes of multiply and rotate, about as fast as memory */
    const uint8_t *b = p; uint64_t l[4] = { h ^ 1, h ^ 2, h ^ 3, h ^ 4 }, w;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) for (int k = 0; k < 4; k++) { memcpy(&w, b + i + 8 * k, 8); l[k] = (l[k] ^ w) * 0x9e3779b97f4a7c15ull; l[k] = l[k] << 29 | l[k] >> 35; }
    for (; i < n; i++) l[0] = (l[0] ^ b[i]) * 0x100000001b3ull;
    for (int k = 0; k < 4; k++) { h = (h ^ l[k]) * 0xbf58476d1ce4e5b9ull; h ^= h >> 31; }
    return h ^ n;
}
static int sd_path(const session *s, const char *name, char *out, size_t cap) {
    int n = snprintf(out, cap, "%s/%s", s->dir, name);
    return (n < 0 || (size_t)n >= cap) ? -1 : 0;
}
/* Return 1 only when the backing path is definitely absent.  Existing but
 * unreadable paths are not safe to replace blindly. */
static int sd_file_missing(const session *s, const struct sd_file *f) {
    char p[1200]; struct stat st;
    if (sd_path(s, f->name, p, sizeof p) != 0) return -1;
    if (!lstat(p, &st)) return 0;
    return errno == ENOENT ? 1 : -1;
}
static void sd_forget(session *s, int i, int unlink_it) {
    if (!s || i < 0 || i >= s->n_file) return;
    char p[1200]; if (unlink_it && sd_path(s, s->file[i].name, p, sizeof p) == 0) unlink(p);
    free(s->file[i].ids); s->file[i] = s->file[--s->n_file];
}
static int sd_valid(const session *s, const sd_head *h, uint64_t bytes) {
    if (!s || !s->e || !h) return 0;
    engine *e = s->e; sd_layout l; uint64_t state, rows, all;
    if (!e->state || !e->rows || h->magic != SD_MAGIC || h->model != s->model ||
        h->n < SD_MIN || h->n >= e->n_ctx) return 0;
    if (sd_u64_from_size(e->state(e, ST_SIZE, h->n, NULL), &state) ||
        sd_u64_from_size(e->rows(e, ST_SIZE, 0, h->n, NULL), &rows) ||
        h->state != state || h->rows != rows || sd_make_layout(h, &l) ||
        sd_u64_from_size(l.all, &all)) return 0;
    return bytes == all;
}
static struct sd_file *sd_reserve(session *s) {
    if (!s || s->n_file < 0 || s->n_file == INT_MAX || (size_t)s->n_file >= SIZE_MAX / sizeof *s->file) return NULL;
    struct sd_file *f = realloc(s->file, sizeof *f * ((size_t)s->n_file + 1));
    if (!f) return NULL;
    s->file = f;
    return f + s->n_file;
}
static struct sd_file *sd_add(session *s) {
    struct sd_file *f = sd_reserve(s); if (!f) return NULL;
    s->n_file++; memset(f, 0, sizeof *f); return f;
}
static int sd_read_full(int fd, void *buf, size_t n) {
    uint8_t *p = buf;
    while (n) {
        const size_t chunk = n > 1024 * 1024 ? 1024 * 1024 : n;
        const ssize_t got = read(fd, p, chunk);
        if (got < 0) { if (errno == EINTR) continue; return -1; }
        if (!got) return -1;
        p += got; n -= (size_t)got;
    }
    return 0;
}
/* Remove selected old entries only after the replacement and its metadata are live.  If an
 * unlink fails, retain that entry rather than losing track of a valid file.  A drop value of
 * SD_DROP_REPLACE also removes skipped duplicate metadata; the pathname of the new entry at
 * old_n is never unlinked while doing so. */
static void sd_evict(session *s, const unsigned char *drop, int old_n) {
    int out = 0;
    for (int i = 0; i < old_n; i++) {
        int remove = drop[i] && (!s->file[i].skip || drop[i] == SD_DROP_REPLACE);
        if (remove && strcmp(s->file[i].name, s->file[old_n].name)) {
            char p[1200]; const int len = snprintf(p, sizeof p, "%s/%s", s->dir, s->file[i].name);
            if (len < 0 || (size_t)len >= sizeof p || (unlink(p) && errno != ENOENT)) {
                fprintf(stderr, "cache: cannot evict %s\n", s->file[i].name); remove = 0;
            }
        }
        if (remove) free(s->file[i].ids);
        else { if (out != i) s->file[out] = s->file[i]; out++; }
    }
    /* The new entry was appended at old_n before any old entry was removed. */
    if (out != old_n) s->file[out] = s->file[old_n];
    s->n_file = out + 1;
    if (s->n_file <= old_n) memset(s->file + s->n_file, 0, sizeof *s->file * (size_t)(old_n + 1 - s->n_file));
}
/* model: a number that changes with the model file and everything that changes the layout */
int session_disk(session *s, const char *dir, int64_t max_bytes, uint64_t model) {
    if (!s || !dir) return -1;
    engine *e = s->e; struct stat st;
    if (!e || !e->state || !e->rows) return -1;
    if (mkdir(dir, 0700) && errno != EEXIST) { fprintf(stderr, "cache: cannot create %s: %s\n", dir, strerror(errno)); return -1; }
    if (lstat(dir, &st) || !S_ISDIR(st.st_mode) || st.st_uid != getuid()) { fprintf(stderr, "cache: %s is not a directory of this user\n", dir); return -1; }
    if (st.st_mode & 077) chmod(dir, 0700);
    s->dir = strdup(dir); if (!s->dir) return -1; s->max_bytes = max_bytes;
    const int probe = e->n_ctx > SD_MIN ? SD_MIN : 1;
    const uint64_t layout[4] = { (uint64_t)e->n_vocab, (uint64_t)e->spec, (uint64_t)e->state(e, ST_SIZE, probe, NULL), (uint64_t)e->rows(e, ST_SIZE, 0, probe, NULL) };
    s->model = mix(model, e->arch, strlen(e->arch)); s->model = mix(s->model, e->kv_type, strlen(e->kv_type)); s->model = mix(s->model, layout, sizeof layout);
    DIR *d = opendir(dir); if (!d) return -1;
    int other = 0; uint64_t sum = 0;
    for (struct dirent *x; (x = readdir(d));) {
        const size_t l = strlen(x->d_name); char p[1200]; if (l < 5 || l >= sizeof s->file->name || strcmp(x->d_name + l - 4, ".f8c")) continue;
        if (sd_path(s, x->d_name, p, sizeof p) != 0) continue;
        const int fd = open(p, O_RDONLY | O_NOFOLLOW | O_CLOEXEC); if (fd < 0) continue;
        sd_head h;
        if (fstat(fd, &st) || !S_ISREG(st.st_mode)) { close(fd); continue; }
        if (st.st_size < (off_t)sizeof h) { close(fd); fprintf(stderr, "cache: removed damaged file %s\n", x->d_name); unlink(p); continue; }
        /* A short read or an allocation failure is not proof of damage.  Leave such a
         * file alone; it can be scanned again after the transient condition clears. */
        if (sd_read_full(fd, &h, sizeof h)) { close(fd); fprintf(stderr, "cache: %s temporarily unavailable, kept\n", x->d_name); continue; }
        const uint64_t file_bytes = (uint64_t)st.st_size;
        if (h.magic == SD_MAGIC && h.model != s->model) { other++; close(fd); continue; }        /* another model's: left alone */
        if (file_bytes > (uint64_t)INT64_MAX || !sd_valid(s, &h, file_bytes)) {
            if (file_bytes > (uint64_t)INT64_MAX) { close(fd); fprintf(stderr, "cache: %s temporarily unavailable, kept\n", x->d_name); continue; }
            close(fd); fprintf(stderr, "cache: removed damaged file %s\n", x->d_name); unlink(p); continue;
        }
        sd_layout layout;
        if (sd_make_layout(&h, &layout)) { close(fd); fprintf(stderr, "cache: removed damaged file %s\n", x->d_name); unlink(p); continue; }
        int *ids = malloc(layout.ids);
        if (!ids) { close(fd); fprintf(stderr, "cache: %s temporarily unavailable, kept\n", x->d_name); continue; }
        if (sd_read_full(fd, ids, layout.ids)) { free(ids); close(fd); fprintf(stderr, "cache: %s temporarily unavailable, kept\n", x->d_name); continue; }
        struct sd_file *f = sd_add(s);
        if (!f) { free(ids); close(fd); fprintf(stderr, "cache: %s temporarily unavailable, kept\n", x->d_name); continue; }
        close(fd);
        snprintf(f->name, sizeof f->name, "%s", x->d_name); f->n = h.n; f->start = h.start; f->ids = ids; f->bytes = (int64_t)file_bytes; f->used = st.st_mtime;
        if (file_bytes > UINT64_MAX - sum) sum = UINT64_MAX; else sum += file_bytes;
    }
    closedir(d);
    fprintf(stderr, "cache: %s, %d conversations (%.0f MB of at most %.0f MB)", dir, s->n_file, sum * 1e-6, max_bytes * 1e-6); if (other) fprintf(stderr, ", %d of other models", other);
    fprintf(stderr, "\n"); return 0;
}
/* longest saved prompt that `ids` starts with; -1 = none */
static int sd_find(const session *s, const int *ids, int np) {
    int b = -1;
    for (int i = 0; i < s->n_file; i++) {
        size_t ib; const struct sd_file *f = &s->file[i];
        if (f->skip || f->n < 0 || f->n > np || !f->ids || sd_ids_bytes(f->n, &ib)) continue;
        if ((b < 0 || f->n > s->file[b].n) && !memcmp(f->ids, ids, ib)) b = i;
    }
    return b;
}
static int sd_load_fail(session *s, int i, int damaged) {
    if (damaged) {
        fprintf(stderr, "cache: %s is damaged, removed\n", s->file[i].name);
        sd_forget(s, i, 1);
    } else {
        fprintf(stderr, "cache: %s temporarily unavailable, left on disk\n", s->file[i].name);
        /* Keep the metadata and its disk-accounting entry.  session_read skips
         * this entry only for the current retry pass; the public wrapper clears
         * the mark so a later request can retry the file. */
        s->file[i].skip = 1;
    }
    return -1;
}
static void sd_clear_skips(session *s) {
    if (!s || !s->file) return;
    for (int i = 0; i < s->n_file; i++) s->file[i].skip = 0;
}
/* rows into the model, the state into *buf. A file that does not add up is removed. */
static int sd_load(session *s, int i, void **buf, size_t *bytes) {
    if (!s || !buf || !bytes || i < 0 || i >= s->n_file) return -1;
    *buf = NULL; *bytes = 0;
    char p[1200];
    if (sd_path(s, s->file[i].name, p, sizeof p) != 0) return sd_load_fail(s, i, 0);
    struct stat st; engine *e = s->e;
    const int fd = open(p, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return sd_load_fail(s, i, 0);
    if (fstat(fd, &st) || !S_ISREG(st.st_mode)) { close(fd); return sd_load_fail(s, i, 0); }
    if (st.st_size <= (off_t)sizeof(sd_head)) { close(fd); return sd_load_fail(s, i, 1); }
    const uint64_t file_bytes = (uint64_t)st.st_size; size_t map_size;
    if (st.st_size < 0 || sd_size_from_u64(file_bytes, &map_size)) { close(fd); return sd_load_fail(s, i, 0); }
    char *m = mmap(NULL, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) { close(fd); return sd_load_fail(s, i, 0); }
    int damaged = 0, ok = 0;
    madvise(m, map_size, MADV_SEQUENTIAL); sd_head h; memcpy(&h, m, sizeof h); const uint64_t sum = h.sum; h.sum = 0;
    sd_layout layout;
    int valid = sd_valid(s, &h, file_bytes);
    if (valid && sd_make_layout(&h, &layout)) valid = 0;
    if (!valid || h.n != s->file[i].n) damaged = 1;
    else if (mix(mix(1, &h, sizeof h), m + sizeof h, map_size - sizeof h) != sum ||
             (s->file[i].ids && memcmp(m + sizeof h, s->file[i].ids, layout.ids) != 0)) damaged = 1;
    else {
        void *out = malloc(layout.state ? layout.state : 1);
        if (out) {
            memcpy(out, m + layout.state_at, layout.state);
            if (e->rows(e, ST_LOAD, 0, h.n, m + layout.rows_at) == layout.rows) { *buf = out; *bytes = layout.state; ok = 1; }
            else {
                /* A short rows load can have partially overwritten the model.  Keep the
                 * existing invalidation behavior for this callback failure. */
                free(out); session_drop(s); damaged = 1;
            }
        }
        /* Allocation failure is transient: retain the metadata and skip this
         * entry only until session_read returns. */
    }
    (void)munmap(m, map_size);
    if (ok) (void)futimens(fd, NULL);
    close(fd);
    if (ok) {
        struct timespec t;
        if (!clock_gettime(CLOCK_REALTIME, &t)) s->file[i].used = t.tv_sec;
        return 0;
    }
    return sd_load_fail(s, i, damaged);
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
static int sd_older(const struct sd_file *a, const struct sd_file *b) {
    return a->start != b->start ? b->start != 0 : a->used < b->used;
}
static unsigned sd_temp_seq;
/* write checkpoint k; its rows must still be in the model */
static void sd_save(session *s, const session_ck *k) {
    if (!s || !k || !s->e || !s->ids || !s->dir || !k->buf) return;
    engine *e = s->e;
    if (!e->state || !e->rows) return;
    const int n = k->pos;
    /* sd_valid only accepts checkpoints strictly inside the context.  Do not
     * write an unloadable entry when a caller evaluates exactly n_ctx tokens. */
    if (n < SD_MIN || e->n_ctx <= n || (size_t)n > (size_t)e->n_ctx + 32) return;
    for (int i = 0; i < n; i++) if (s->ids[i] >= MEDIA_ID) return;             /* pictures are known only to this process */
    char p[1200] = { 0 }, t[1210] = { 0 }, name[40] = { 0 };
    sd_layout layout = { 0 }; sd_head h; struct statvfs vf;
    int *ids_copy = NULL; unsigned char *drop = NULL; struct sd_file *slot = NULL;
    char *m = MAP_FAILED; int fd = -1, have_temp = 0, old_n = s->n_file;
    const size_t rows_size = e->rows(e, ST_SIZE, 0, n, NULL); uint64_t state64, rows64, all64;
    if (sd_u64_from_size(k->n, &state64) || sd_u64_from_size(rows_size, &rows64)) return;
    h = (sd_head){ SD_MAGIC, s->model, 0, n, k->start, state64, rows64, { 0 } };
    if (sd_make_layout(&h, &layout) || sd_u64_from_size(layout.all, &all64) || all64 > (uint64_t)INT64_MAX) return;
    const size_t ib = layout.ids;
    if (old_n) {
        drop = calloc((size_t)old_n, 1);
        if (!drop) goto fail;
    }

    /* A matching entry suppresses saving only while its backing file exists.
     * A missing file must be recreated, including when the fresh evaluation
     * is kept in an in-memory checkpoint until a later flush.  Other filesystem
     * errors are conservatively left for a later load attempt. */
    for (int i = 0; i < old_n; i++) {
        const struct sd_file *old = &s->file[i];
        if (old->n == n && old->ids && !memcmp(old->ids, s->ids, ib)) {
            if (sd_file_missing(s, old) != 1) goto fail;
            drop[i] = SD_DROP_REPLACE;
        }
    }

    /* Plan eviction without touching either the array or the files.  In particular,
     * an entry that cannot fit must not cause the old cache to be emptied. */
    uint64_t sum = all64;
    for (int i = 0; i < old_n; i++) {
        const struct sd_file *old = &s->file[i]; size_t old_ib = 0;
        if (drop[i] == SD_DROP_REPLACE) {
            /* Replace stale metadata only after the new file is live; its old
             * bytes are no longer part of the cache total. */
            continue;
        }
        const int obsolete = !old->skip && !old->start && old->n > 0 && old->n < n && old->ids &&
                             !sd_ids_bytes(old->n, &old_ib) && !memcmp(old->ids, s->ids, old_ib);
        if (obsolete) drop[i] = 1;
        else {
            if (old->bytes < 0 || (uint64_t)old->bytes > UINT64_MAX - sum) goto fail;
            sum += (uint64_t)old->bytes;
        }
    }
    const uint64_t limit = s->max_bytes > 0 ? (uint64_t)s->max_bytes : 0;
    while (sum > limit) {
        int o = -1;
        for (int i = 0; i < old_n; i++) if (!drop[i] && !s->file[i].skip &&
            (o < 0 || sd_older(&s->file[i], &s->file[o]))) o = i;
        if (o < 0 || s->file[o].bytes < 0 || (uint64_t)s->file[o].bytes > sum) goto fail;
        sum -= (uint64_t)s->file[o].bytes; drop[o] = 1;
    }
    if (!statvfs(s->dir, &vf)) {
        const uint64_t reserve = (uint64_t)1 << 30, frsize = (uint64_t)vf.f_frsize;
        if (!frsize || vf.f_bavail > UINT64_MAX / frsize || all64 > UINT64_MAX - reserve) goto fail;
        const uint64_t available = (uint64_t)vf.f_bavail * frsize, needed = all64 + reserve;
        if (available < needed) { fprintf(stderr, "cache: less than 1 GB would stay free, nothing saved\n"); goto fail; }
    }
    const int name_len = snprintf(name, sizeof name, "%016llx.f8c", (unsigned long long)mix(s->model, s->ids, ib));
    const int path_len = snprintf(p, sizeof p, "%s/%s", s->dir, name);
    if (name_len < 0 || (size_t)name_len >= sizeof name || path_len < 0 || (size_t)path_len >= sizeof p) goto fail;
    /* A hash collision must not let deferred eviction unlink the replacement. */
    for (int i = 0; i < old_n; i++)
        if (!strcmp(s->file[i].name, name) && drop[i] != SD_DROP_REPLACE) goto fail;

    /* All allocations which can fail are done before the temporary file or any old
     * entry is touched.  The reserved slot is filled only after rename succeeds. */
    ids_copy = malloc(ib); if (!ids_copy) goto fail;
    memcpy(ids_copy, s->ids, ib);
    slot = sd_reserve(s); if (!slot) goto fail;
    memset(slot, 0, sizeof *slot);
    unsigned temp_tries = 0;
    for (;;) {
        const int temp_len = snprintf(t, sizeof t, "%s.new.%ld.%u", p, (long)getpid(), sd_temp_seq++);
        if (temp_len < 0 || (size_t)temp_len >= sizeof t) goto fail;
        fd = open(t, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd >= 0) { have_temp = 1; break; }
        if (errno != EEXIST || ++temp_tries >= 100) goto fail;
    }
    off_t off_all;
    if (sd_off_size(layout.all, &off_all) || posix_fallocate(fd, 0, off_all)) goto fail;
    m = mmap(NULL, layout.all, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) goto fail;
    memcpy(m + sizeof h, s->ids, ib);
    memcpy(m + layout.state_at, k->buf, layout.state);
    if (e->rows(e, ST_SAVE, 0, n, m + layout.rows_at) != layout.rows) goto fail;
    h.sum = mix(mix(1, &h, sizeof h), m + sizeof h, layout.all - sizeof h);
    memcpy(m, &h, sizeof h);
    if (msync(m, layout.all, MS_SYNC) || munmap(m, layout.all)) goto fail;
    m = MAP_FAILED;
    if (fsync(fd)) goto fail;
    const int close_result = close(fd); fd = -1; if (close_result) goto fail;
    if (rename(t, p)) goto fail;

    /* No allocation or fallible operation remains between rename and installing
     * the metadata.  Only now may planned old entries be evicted. */
    slot->ids = ids_copy; snprintf(slot->name, sizeof slot->name, "%s", name);
    slot->n = n; slot->start = k->start; slot->bytes = (int64_t)layout.all;
    struct timespec now; slot->used = !clock_gettime(CLOCK_REALTIME, &now) ? now.tv_sec : 0;
    s->n_file++;
    if (drop) sd_evict(s, drop, old_n);
    free(drop);
    return;
fail:
    if (m != MAP_FAILED) munmap(m, layout.all);
    if (fd >= 0) close(fd);
    if (have_temp) unlink(t);
    free(drop); free(ids_copy);
}
/* save what is not on disk yet: the end of the system prompt and the end of the last prompt */
void session_flush(session *s) {
    if (!s->dir) return;
    const session_ck *last = NULL;
    for (int i = 0; i < SESSION_CKPTS; i++) { const session_ck *k = &s->ck[i]; if (!k->pos || k->pos > s->n) continue; if (k->start) sd_save(s, k); else if (!last || k->pos > last->pos) last = k; }
    if (last) sd_save(s, last);
}
