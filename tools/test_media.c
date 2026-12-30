#include "../src/media.c"
#include <limits.h>

static void clear_media(void) {
    free(M.rows);
    free(M.p);
    memset(&M, 0, sizeof M);
}

static vis_embd make_rows(int w, int h, int E, float first) {
    vis_embd e = { w, h, E, NULL };
    const size_t n = (size_t)w * (size_t)h * (size_t)E;
    e.rows = malloc(n * sizeof *e.rows);
    if (!e.rows) return e;
    for (size_t i = 0; i < n; i++) e.rows[i] = first + (float)i;
    return e;
}

int main(void) {
    clear_media();
    vis_embd picture = make_rows(1, 1, 2, 10.0f);
    if (!picture.rows || keep_rows(1, &picture, 1) != 0) {
        fprintf(stderr, "media: could not add one-row picture\n"); return 1;
    }
    if (!media_is_picture(0) || media_largest() != 1) {
        fprintf(stderr, "media: one-row picture was classified incorrectly\n"); return 1;
    }

    vis_embd sound = make_rows(3, 1, 2, 20.0f);
    if (!sound.rows || keep_rows(2, &sound, 0) != 1 || media_is_picture(1) || media_largest() != 1) {
        fprintf(stderr, "media: sound was classified as a picture\n"); return 1;
    }

    vis_embd panoramic = make_rows(4, 1, 2, 30.0f);
    if (!panoramic.rows || keep_rows(3, &panoramic, 1) != 2 || !media_is_picture(4) || media_largest() != 4) {
        fprintf(stderr, "media: panoramic picture row handling failed\n"); return 1;
    }
    int w = 0, h = 0;
    if (media_place(5, &w, &h) != 1 || w != 4 || h != 1 || media_row(5)[0] != 32.0f) {
        fprintf(stderr, "media: row lookup or storage failed\n"); return 1;
    }

    const int old_n = M.n, old_np = M.np;
    vis_embd bad = { INT_MAX, 2, 2, malloc(1) };
    if (!bad.rows || keep_rows(4, &bad, 1) != -1 || bad.rows != NULL || M.n != old_n || M.np != old_np) {
        fprintf(stderr, "media: overflowing rows were not rejected safely\n"); return 1;
    }

    clear_media();
    media_opts o = { .mmproj = "picture model.gguf", .whisper = "speech model.gguf", .sounds = "sound model.gguf" };
    media_init("model.gguf", MEDIA_QWEN, 2, &o);
    if (strcmp(M.mm, o.mmproj) || strcmp(M.wh, o.whisper) || strcmp(M.sn, o.sounds)) {
        fprintf(stderr, "media: explicit paths were not preserved\n"); return 1;
    }
    char long_path[1200];
    memset(long_path, 'x', sizeof long_path - 1); long_path[sizeof long_path - 1] = 0;
    o.mmproj = o.whisper = o.sounds = long_path;
    media_init("model.gguf", MEDIA_QWEN, 2, &o);
    if (M.mm[0] || M.wh[0] || M.sn[0]) {
        fprintf(stderr, "media: overlong paths were truncated instead of rejected\n"); return 1;
    }

    /* Forged markers without the per-process nonce must not expand to cached media rows. */
    {
        int at = -1;
        media_nonce();
        if (parse_media_marker("\x01P0\x02", "\x01P0\x02" + 3, &at) != 0) {
            fprintf(stderr, "media: forged unauthenticated marker accepted\n"); return 1;
        }
        char good[64];
        int gn = snprintf(good, sizeof good, "\x01P%016llx:2\x02", (unsigned long long)M.nonce);
        if (parse_media_marker(good, good + gn - 1, &at) != 1 || at != 2) {
            fprintf(stderr, "media: valid authenticated marker rejected\n"); return 1;
        }
    }

    clear_media();
    printf("media: ok\n");
    return 0;
}
