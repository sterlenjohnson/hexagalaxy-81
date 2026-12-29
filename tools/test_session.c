/* Disk restore must not depend on having a free in-memory checkpoint slot. */
#include "../src/session.c"
#include <sys/stat.h>

typedef struct {
    int pos, calls, last_pos, loads, state_pos, state_fail, back_any;
    int rows[256], rows_loads, rows_from, rows_to, rows_fail;
} mock;

static size_t mock_state(engine *e, int dir, int pos, void *buf) {
    mock *m = e->m; st_io o = { dir, buf, 0 };
    if (dir == ST_LOAD) {
        int saved = 0; st_copy(&o, &saved, sizeof saved);
        m->pos = saved; m->loads++; m->state_pos = pos;
    } else st_copy(&o, &m->pos, sizeof m->pos);
    return m->state_fail && dir != ST_SIZE ? o.n - 1 : o.n;
}
static size_t mock_rows(engine *e, int dir, int from, int to, void *buf) {
    mock *m = e->m; if (from < 0 || to < from || to > 256) return 0;
    const size_t bytes = (size_t)(to - from) * sizeof(int); st_io o = { dir, buf, 0 };
    st_copy(&o, m->rows + from, bytes);
    if (dir == ST_LOAD) { m->rows_loads++; m->rows_from = from; m->rows_to = to; }
    return dir == ST_LOAD && m->rows_fail ? bytes - 1 : o.n;
}
static int mock_read(engine *e, const int *ids, int n, int pos) {
    mock *m = e->m; m->calls++; m->last_pos = pos; m->pos = pos + n;
    for (int i = 0; i < n; i++) m->rows[pos + i] = ids[i];
    return 0;
}
static void reset_mock(mock *m) {
    m->pos = m->calls = m->loads = m->state_pos = m->state_fail = m->back_any = 0; m->last_pos = -1;
    m->rows_loads = m->rows_from = m->rows_to = m->rows_fail = 0;
    for (int i = 0; i < 256; i++) m->rows[i] = -1;
}
static int rows_match(const mock *m, const int *ids, int n) {
    for (int i = 0; i < n; i++) if (m->rows[i] != ids[i]) return 0;
    return 1;
}
static int mock_back(engine *e, int from, int to) { mock *m = e->m; return from == to || (from == 0 && m->back_any); }

static void init_engine(engine *e, mock *m) {
    memset(e, 0, sizeof *e); e->m = m; e->n_ctx = 256; e->n_vocab = 128;
    e->arch = "mock"; e->kv_type = "mock"; e->read = mock_read; e->back = mock_back;
    e->state = mock_state; e->rows = mock_rows;
}

static void clean_dir(const char *dir) {
    DIR *d = opendir(dir); if (!d) return;
    for (struct dirent *x; (x = readdir(d));) {
        if (!strcmp(x->d_name, ".") || !strcmp(x->d_name, "..")) continue;
        char p[1200]; snprintf(p, sizeof p, "%s/%s", dir, x->d_name); unlink(p);
    }
    closedir(d); rmdir(dir);
}

int main(void) {
    int bad = 0; char dir[] = "tools/out/test/session-XXXXXX";
    mkdir("tools/out/test", 0700); if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    int ids[80]; for (int i = 0; i < 80; i++) ids[i] = i + 1;
    engine e; mock m = { 0 }; init_engine(&e, &m); session s;

    setenv("FOLD8_CKPTS", "1", 1);
    if (session_init(&s, &e) || session_disk(&s, dir, 1 << 20, 1234)) return 1;
    if (session_read(&s, ids, 80, 0) != 0) bad = 1;
    session_flush(&s);
    if (s.n_file != 1) { fprintf(stderr, "session: test checkpoint was not saved\n"); bad = 1; }
    session_free(&s);

    /* With no in-memory slots, the prompt is written before generation moves its rows. */
    clean_dir(dir);
    setenv("FOLD8_CKPTS", "0", 1); reset_mock(&m);
    if (session_init(&s, &e) || session_disk(&s, dir, 1 << 20, 1234)) return 1;
    if (session_read(&s, ids, 80, 0) != 0 || s.n_file != 1) {
        fprintf(stderr, "session: no disk checkpoint without in-memory slots: files=%d\n", s.n_file); bad = 1;
    }
    session_free(&s);

    /* Reopen the same cache with no in-memory checkpoint slots.  A positional model
     * must not roll back from an empty session and skip this restore. */
    setenv("FOLD8_CKPTS", "0", 1); reset_mock(&m); m.back_any = 1;
    if (session_init(&s, &e) || session_disk(&s, dir, 1 << 20, 1234)) return 1;
    int from = session_read(&s, ids, 80, 0);
    if (from != 80 || m.calls != 0 || m.pos != 80 || m.loads != 1 || m.state_pos != 80 ||
        m.rows_loads != 1 || m.rows_from != 0 || m.rows_to != 80 || !rows_match(&m, ids, 80)) {
        fprintf(stderr, "session: disk restore without checkpoints: from=%d, reads=%d, last_pos=%d, pos=%d, loads=%d, state_pos=%d, rows=%d..%d\n",
                from, m.calls, m.last_pos, m.pos, m.loads, m.state_pos, m.rows_from, m.rows_to); bad = 1;
    }
    session_free(&s);

    /* The same disk state can also be resumed when the new prompt extends it. */
    reset_mock(&m);
    if (session_init(&s, &e) || session_disk(&s, dir, 1 << 20, 1234)) return 1;
    int extended[100]; memcpy(extended, ids, sizeof ids); for (int i = 80; i < 100; i++) extended[i] = i + 1;
    from = session_read(&s, extended, 100, 0);
    if (from != 80 || m.calls != 1 || m.last_pos != 80 || m.pos != 100 || m.loads != 1 || m.state_pos != 80 ||
        m.rows_loads != 1 || m.rows_to != 80 || !rows_match(&m, extended, 100)) {
        fprintf(stderr, "session: extended disk restore: from=%d, reads=%d, last_pos=%d, pos=%d, loads=%d, state_pos=%d, rows=%d..%d\n",
                from, m.calls, m.last_pos, m.pos, m.loads, m.state_pos, m.rows_from, m.rows_to); bad = 1;
    }
    session_free(&s);

    /* Recreate the 80-token entry for the short-state-load case. */
    clean_dir(dir);
    setenv("FOLD8_CKPTS", "0", 1); reset_mock(&m);
    if (session_init(&s, &e) || session_disk(&s, dir, 1 << 20, 1234)) return 1;
    if (session_read(&s, ids, 80, 0) != 0) bad = 1;
    session_free(&s);

    /* A short state load with a checkpoint slot must fail rather than sample partial state. */
    setenv("FOLD8_CKPTS", "1", 1); reset_mock(&m); m.state_fail = 1;
    if (session_init(&s, &e) || session_disk(&s, dir, 1 << 20, 1234)) return 1;
    from = session_read(&s, ids, 80, 0);
    if (from != -1 || m.calls != 0 || m.loads != 1) {
        fprintf(stderr, "session: short state load was accepted: from=%d, reads=%d, loads=%d\n", from, m.calls, m.loads); bad = 1;
    }
    session_free(&s);

    /* A short row load is a damaged cache entry and invalidates in-memory checkpoints
     * whose rows may have been partially overwritten before the load failed. */
    setenv("FOLD8_CKPTS", "2", 1); reset_mock(&m); m.rows_fail = 1;
    if (session_init(&s, &e) || session_disk(&s, dir, 1 << 20, 1234)) return 1;
    if (session_read(&s, ids, 10, 0) != 0 || s.ck[0].pos != 10) {
        fprintf(stderr, "session: setup checkpoint failed: pos=%d\n", s.ck[0].pos); bad = 1;
    }
    from = session_read(&s, extended, 100, 0);
    if (from != 0 || m.calls != 2 || m.last_pos != 0 || m.pos != 100 || !rows_match(&m, extended, 100)) {
        fprintf(stderr, "session: short row load was not rejected cleanly: from=%d, reads=%d, last_pos=%d, pos=%d, files=%d\n",
                from, m.calls, m.last_pos, m.pos, s.n_file); bad = 1;
    }
    session_free(&s); clean_dir(dir);

    /* A short checkpoint save must not leave a live checkpoint behind. */
    setenv("FOLD8_CKPTS", "1", 1); reset_mock(&m); m.state_fail = 1;
    if (session_init(&s, &e)) return 1;
    if (session_read(&s, ids, 80, 0) != 0 || s.ck[0].pos != 0) {
        fprintf(stderr, "session: short checkpoint save left pos=%d\n", s.ck[0].pos); bad = 1;
    }
    session_free(&s);
    /* session_trim frees non-start checkpoints first, then start checkpoints when keep_start=0. */
    setenv("FOLD8_CKPTS", "3", 1); reset_mock(&m);
    if (session_init(&s, &e)) return 1;
    if (session_read(&s, extended, 100, 70) != 0) bad = 1;
    if (!session_trim(&s, 1) || !s.ck[0].pos || !s.ck[0].start) {
        fprintf(stderr, "session: trim(keep_start=1) did not preserve start checkpoint\n"); bad = 1;
    }
    if (!session_trim(&s, 0) || s.ck[0].pos || s.ck[0].buf) {
        fprintf(stderr, "session: trim(keep_start=0) did not free start checkpoint\n"); bad = 1;
    }
    session_free(&s);
    if (!bad) printf("session: ok\n");
    return bad != 0;
}
