#define _GNU_SOURCE
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct { const uint8_t *p, *end; } cur;

static int have(cur *c, size_t n) { return (size_t)(c->end - c->p) >= n; }
static uint32_t cu32(cur *c) { uint32_t v; memcpy(&v, c->p, 4); c->p += 4; return v; }
static uint64_t cu64(cur *c) { uint64_t v; memcpy(&v, c->p, 8); c->p += 8; return v; }

static size_t type_size(uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

static char *cstr(cur *c) {
    if (!have(c, 8)) return NULL;
    uint64_t n = cu64(c);
    if (n > (uint64_t)(c->end - c->p)) return NULL;
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return NULL;
    memcpy(s, c->p, (size_t)n);
    s[n] = 0;
    c->p += n;
    return s;
}

static int gguf_type_layout(uint32_t type, size_t *blck, size_t *tsize) {
    switch (type) {
    case 0:  *blck = 1;   *tsize = 4;   return 1; /* F32 */
    case 1:  *blck = 1;   *tsize = 2;   return 1; /* F16 */
    case 2:  *blck = 32;  *tsize = 18;  return 1; /* Q4_0 */
    case 3:  *blck = 32;  *tsize = 20;  return 1; /* Q4_1 */
    case 6:  *blck = 32;  *tsize = 22;  return 1; /* Q5_0 */
    case 7:  *blck = 32;  *tsize = 24;  return 1; /* Q5_1 */
    case 8:  *blck = 32;  *tsize = 34;  return 1; /* Q8_0 */
    case 9:  *blck = 32;  *tsize = 36;  return 1; /* Q8_1 */
    case 10: *blck = 256; *tsize = 84;  return 1; /* Q2_K */
    case 11: *blck = 256; *tsize = 110; return 1; /* Q3_K */
    case 12: *blck = 256; *tsize = 144; return 1; /* Q4_K */
    case 13: *blck = 256; *tsize = 176; return 1; /* Q5_K */
    case 14: *blck = 256; *tsize = 210; return 1; /* Q6_K */
    case 15: *blck = 256; *tsize = 292; return 1; /* Q8_K */
    case 16: *blck = 256; *tsize = 66;  return 1; /* IQ2_XXS */
    case 17: *blck = 256; *tsize = 74;  return 1; /* IQ2_XS */
    case 18: *blck = 256; *tsize = 98;  return 1; /* IQ3_XXS */
    case 19: *blck = 256; *tsize = 50;  return 1; /* IQ1_S */
    case 20: *blck = 32;  *tsize = 18;  return 1; /* IQ4_NL */
    case 21: *blck = 256; *tsize = 110; return 1; /* IQ3_S */
    case 22: *blck = 256; *tsize = 82;  return 1; /* IQ2_S */
    case 23: *blck = 256; *tsize = 136; return 1; /* IQ4_XS */
    case 24: *blck = 1;   *tsize = 1;   return 1; /* I8 */
    case 25: *blck = 1;   *tsize = 2;   return 1; /* I16 */
    case 26: *blck = 1;   *tsize = 4;   return 1; /* I32 */
    case 27: *blck = 1;   *tsize = 8;   return 1; /* I64 */
    case 28: *blck = 1;   *tsize = 8;   return 1; /* F64 */
    case 29: *blck = 256; *tsize = 56;  return 1; /* IQ1_M */
    case 30: *blck = 1;   *tsize = 2;   return 1; /* BF16 */
    case 34: *blck = 256; *tsize = 54;  return 1; /* TQ1_0 */
    case 35: *blck = 256; *tsize = 66;  return 1; /* TQ2_0 */
    case 42: *blck = 64;  *tsize = 18;  return 1; /* Q2_0 */
    default: return 0;
    }
}

static int gguf_tensor_fits(const gguf_tensor *t, size_t data_off, size_t file_size) {
    if (data_off > file_size || t->offset > (uint64_t)(file_size - data_off)) return 0;
    size_t blck = 0, tsize = 0;
    if (!gguf_type_layout(t->type, &blck, &tsize)) return 1;
    if (t->ndim == 0) return 1;
    uint64_t ne0 = t->dims[0];
    if (ne0 % blck != 0) return 0;
    uint64_t nb0 = ne0 / blck;
    if (nb0 > (uint64_t)(SIZE_MAX / tsize)) return 0;
    size_t bytes = (size_t)nb0 * tsize;
    for (uint32_t d = 1; d < t->ndim; d++) {
        if (t->dims[d] > 0 && bytes > SIZE_MAX / (size_t)t->dims[d]) return 0;
        bytes *= (size_t)t->dims[d];
    }
    return bytes <= (file_size - data_off - (size_t)t->offset);
}

static int parse_array(cur *c, gguf_kv *kv) {
    if (!have(c, 12)) return -1;
    kv->etype = cu32(c);
    kv->n = cu64(c);
    if (kv->etype == 8) {
        if (kv->n > (uint64_t)(c->end - c->p)) return -1;
        char **arr = (char **)calloc((size_t)kv->n, sizeof(char *));
        if (!arr) return -1;
        for (uint64_t i = 0; i < kv->n; i++) {
            arr[i] = cstr(c);
            if (!arr[i]) return -1;
        }
        kv->data = arr;
    } else {
        size_t esz = type_size(kv->etype);
        if (!esz) return -1;
        if (kv->n > (uint64_t)(c->end - c->p) / esz) return -1;
        size_t bytes = (size_t)kv->n * esz;
        void *d = malloc(bytes ? bytes : 1);
        if (!d) return -1;
        memcpy(d, c->p, bytes);
        c->p += bytes;
        kv->data = d;
    }
    return 0;
}

int gguf_open(gguf_file *g, const char *path) {
    memset(g, 0, sizeof(*g));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return -1; }
    g->size = (size_t)st.st_size;
    g->map = (uint8_t *)mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) { perror("mmap"); g->map = NULL; return -1; }
    g->maps = (void **)calloc(1, sizeof(void *));
    g->map_sizes = (size_t *)calloc(1, sizeof(size_t));
    if (!g->maps || !g->map_sizes) return -1;
    g->maps[0] = g->map;
    g->map_sizes[0] = g->size;
    g->n_maps = 1;

    cur c = { g->map, g->map + g->size };
    if (!have(&c, 24) || memcmp(c.p, "GGUF", 4) != 0) { fprintf(stderr, "not a GGUF file\n"); return -1; }
    c.p += 4;
    uint32_t ver = cu32(&c);
    if (ver < 2 || ver > 3) { fprintf(stderr, "unsupported GGUF version %u\n", ver); return -1; }
    g->n_tensors = cu64(&c);
    g->n_kv = cu64(&c);
    if (g->n_kv > 4096 || g->n_tensors > 65536) { fprintf(stderr, "bad gguf counts\n"); return -1; }

    g->kvs = (gguf_kv *)calloc((size_t)g->n_kv, sizeof(gguf_kv));
    if (g->n_kv && !g->kvs) { gguf_close(g); return -1; }
    for (uint64_t i = 0; i < g->n_kv; i++) {
        gguf_kv *kv = &g->kvs[i];
        kv->key = cstr(&c);
        if (!kv->key || !have(&c, 4)) { fprintf(stderr, "bad gguf kv\n"); gguf_close(g); return -1; }
        kv->type = cu32(&c);
        switch (kv->type) {
        case 0: if (!have(&c, 1)) { gguf_close(g); return -1; } kv->u64 = c.p[0]; c.p += 1; break;
        case 1: if (!have(&c, 1)) { gguf_close(g); return -1; } kv->u64 = (uint64_t)(int64_t)(int8_t)c.p[0]; c.p += 1; break;
        case 2: { if (!have(&c, 2)) { gguf_close(g); return -1; } uint16_t v; memcpy(&v, c.p, 2); kv->u64 = v; c.p += 2; break; }
        case 3: { if (!have(&c, 2)) { gguf_close(g); return -1; } int16_t v; memcpy(&v, c.p, 2); kv->u64 = (uint64_t)(int64_t)v; c.p += 2; break; }
        case 4: if (!have(&c, 4)) { gguf_close(g); return -1; } kv->u64 = cu32(&c); break;
        case 5: { if (!have(&c, 4)) { gguf_close(g); return -1; } int32_t v; memcpy(&v, c.p, 4); kv->u64 = (uint64_t)(int64_t)v; c.p += 4; break; }
        case 6: { if (!have(&c, 4)) { gguf_close(g); return -1; } float v; memcpy(&v, c.p, 4); kv->f64 = v; c.p += 4; break; }
        case 7: if (!have(&c, 1)) { gguf_close(g); return -1; } kv->u64 = c.p[0]; c.p += 1; break;
        case 8: kv->str = cstr(&c); if (!kv->str) { gguf_close(g); return -1; } break;
        case 9: if (parse_array(&c, kv) != 0) { gguf_close(g); return -1; } break;
        case 10: if (!have(&c, 8)) { gguf_close(g); return -1; } kv->u64 = cu64(&c); break;
        case 11: if (!have(&c, 8)) { gguf_close(g); return -1; } kv->u64 = cu64(&c); break;
        case 12: { if (!have(&c, 8)) { gguf_close(g); return -1; } double v; memcpy(&v, c.p, 8); kv->f64 = v; c.p += 8; break; }
        default: fprintf(stderr, "unknown gguf kv type %u\n", kv->type); gguf_close(g); return -1;
        }
    }

    uint64_t align = gguf_u64(g, "general.alignment", 32);
    if (align == 0 || align > 65536 || (align & (align - 1))) align = 32;

    g->tensors = (gguf_tensor *)calloc((size_t)g->n_tensors, sizeof(gguf_tensor));
    if (g->n_tensors && !g->tensors) { gguf_close(g); return -1; }
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        t->name = cstr(&c);
        if (!t->name || !have(&c, 4)) { fprintf(stderr, "bad gguf tensor\n"); gguf_close(g); return -1; }
        t->ndim = cu32(&c);
        if (t->ndim > 4 || !have(&c, (size_t)t->ndim * 8u + 12u)) { fprintf(stderr, "bad tensor ndim/header\n"); gguf_close(g); return -1; }
        for (uint32_t d = 0; d < t->ndim; d++) t->dims[d] = cu64(&c);
        t->type = cu32(&c);
        t->offset = cu64(&c);
    }
    size_t hdr = (size_t)(c.p - g->map);
    if (hdr > g->size || (size_t)align - 1u > SIZE_MAX - hdr) { fprintf(stderr, "bad gguf data offset\n"); gguf_close(g); return -1; }
    g->data_off = ((hdr + (size_t)align - 1u) / (size_t)align) * (size_t)align;
    if (g->data_off > g->size) { fprintf(stderr, "bad gguf data offset\n"); gguf_close(g); return -1; }
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        if (!gguf_tensor_fits(t, g->data_off, g->size)) { fprintf(stderr, "tensor %s out of bounds\n", t->name); gguf_close(g); return -1; }
        t->data = g->map + g->data_off + (size_t)t->offset;
    }
    return 0;
}

static int skip_kv_value(cur *c, uint32_t type) {
    switch (type) {
    case 0: case 1: case 7: if (!have(c, 1)) return -1; c->p += 1; return 0;
    case 2: case 3: if (!have(c, 2)) return -1; c->p += 2; return 0;
    case 4: case 5: case 6: if (!have(c, 4)) return -1; c->p += 4; return 0;
    case 10: case 11: case 12: if (!have(c, 8)) return -1; c->p += 8; return 0;
    case 8: {
        if (!have(c, 8)) return -1;
        uint64_t n = cu64(c);
        if (!have(c, (size_t)n)) return -1;
        c->p += n;
        return 0;
    }
    case 9: {
        if (!have(c, 12)) return -1;
        uint32_t et = cu32(c);
        uint64_t n = cu64(c);
        if (et == 8) {
            for (uint64_t i = 0; i < n; i++) {
                if (skip_kv_value(c, 8) != 0) return -1;
            }
            return 0;
        }
        size_t esz = type_size(et);
        if (!esz || n > (uint64_t)(c->end - c->p) / esz) return -1;
        c->p += (size_t)n * esz;
        return 0;
    }
    default: return -1;
    }
}

int gguf_add_shard(gguf_file *g, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return -1; }
    size_t sz = (size_t)st.st_size;
    uint8_t *map = (uint8_t *)mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { perror("mmap shard"); return -1; }
    /* Engram rows are gathered randomly over a huge table; readahead is pure waste. */
    madvise(map, sz, MADV_RANDOM);

    cur c = { map, map + sz };
    if (!have(&c, 24) || memcmp(c.p, "GGUF", 4) != 0) {
        fprintf(stderr, "shard not GGUF: %s\n", path); munmap(map, sz); return -1;
    }
    c.p += 4;
    uint32_t ver = cu32(&c);
    if (ver < 2 || ver > 3) { munmap(map, sz); return -1; }
    uint64_t nt = cu64(&c), nkv = cu64(&c);
    if (nkv > 4096 || nt > 65536) { munmap(map, sz); return -1; }
    for (uint64_t i = 0; i < nkv; i++) {
        char *k = cstr(&c);
        if (!k || !have(&c, 4)) { free(k); munmap(map, sz); return -1; }
        free(k);
        uint32_t t = cu32(&c);
        if (skip_kv_value(&c, t) != 0) { munmap(map, sz); return -1; }
    }
    uint64_t align = gguf_u64(g, "general.alignment", 32);
    if (align == 0 || align > 65536 || (align & (align - 1))) align = 32;

    uint64_t old_nt = g->n_tensors;
    if (nt > 65536 || old_nt > (uint64_t)(SIZE_MAX / sizeof(gguf_tensor)) - nt) { munmap(map, sz); return -1; }
    gguf_tensor *nts = (gguf_tensor *)realloc(g->tensors, (size_t)(old_nt + nt) * sizeof(gguf_tensor));
    if (!nts) { munmap(map, sz); return -1; }
    g->tensors = nts;
    memset(g->tensors + old_nt, 0, (size_t)nt * sizeof(gguf_tensor));

    for (uint64_t i = 0; i < nt; i++) {
        gguf_tensor *t = &g->tensors[old_nt + i];
        t->name = cstr(&c);
        if (!t->name || !have(&c, 4)) goto shard_fail;
        t->ndim = cu32(&c);
        if (t->ndim > 4 || !have(&c, (size_t)t->ndim * 8u + 12u)) goto shard_fail;
        for (uint32_t d = 0; d < t->ndim; d++) t->dims[d] = cu64(&c);
        t->type = cu32(&c);
        t->offset = cu64(&c);
    }
    size_t hdr = (size_t)(c.p - map);
    if (hdr > sz || (size_t)align - 1u > SIZE_MAX - hdr) goto shard_fail;
    size_t data_off = ((hdr + (size_t)align - 1u) / (size_t)align) * (size_t)align;
    if (data_off > sz) goto shard_fail;
    for (uint64_t i = 0; i < nt; i++) {
        gguf_tensor *t = &g->tensors[old_nt + i];
        if (!gguf_tensor_fits(t, data_off, sz)) { fprintf(stderr, "shard tensor %s out of bounds\n", t->name); goto shard_fail; }
        t->data = map + data_off + (size_t)t->offset;
    }

    void **nm = (void **)realloc(g->maps, (size_t)(g->n_maps + 1) * sizeof(void *));
    if (!nm) goto shard_fail;
    g->maps = nm;
    size_t *ns = (size_t *)realloc(g->map_sizes, (size_t)(g->n_maps + 1) * sizeof(size_t));
    if (!ns) goto shard_fail;
    g->map_sizes = ns;
    g->maps[g->n_maps] = map;
    g->map_sizes[g->n_maps] = sz;
    g->n_maps++;
    g->n_tensors = old_nt + nt;
    return 0;
shard_fail:
    for (uint64_t i = 0; i < nt; i++) { free(g->tensors[old_nt + i].name); g->tensors[old_nt + i].name = NULL; }
    munmap(map, sz);
    return -1;
}

void gguf_close(gguf_file *g) {
    if (g->maps) {
        for (int i = 0; i < g->n_maps; i++)
            if (g->maps[i]) munmap(g->maps[i], g->map_sizes[i]);
    }
    free(g->maps);
    free(g->map_sizes);
    if (g->tensors) {
        for (uint64_t i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
        free(g->tensors);
    }
    if (g->kvs) {
        for (uint64_t i = 0; i < g->n_kv; i++) {
            gguf_kv *kv = &g->kvs[i];
            free(kv->key);
            free(kv->str);
            if (kv->type == 9 && kv->data) {
                if (kv->etype == 8) {
                    char **a = (char **)kv->data;
                    for (uint64_t j = 0; j < kv->n; j++) free(a[j]);
                }
                free(kv->data);
            }
        }
        free(g->kvs);
    }
    memset(g, 0, sizeof(*g));
}

gguf_tensor *gguf_find(gguf_file *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}

gguf_kv *gguf_find_kv(gguf_file *g, const char *key) {
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (strcmp(g->kvs[i].key, key) == 0) return &g->kvs[i];
    return NULL;
}

uint64_t gguf_u64(gguf_file *g, const char *key, uint64_t def) {
    gguf_kv *kv = gguf_find_kv(g, key);
    return kv ? kv->u64 : def;
}
float gguf_f32(gguf_file *g, const char *key, float def) {
    gguf_kv *kv = gguf_find_kv(g, key);
    return kv ? (float)kv->f64 : def;
}
int gguf_peek_arch(const char *path, char *out, size_t cap) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    size_t sz = (size_t)st.st_size;
    uint8_t *map = (uint8_t *)mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return -1;
    cur c = { map, map + sz };
    int rc = -1;
    if (have(&c, 24) && memcmp(c.p, "GGUF", 4) == 0) {
        c.p += 4;
        uint32_t ver = cu32(&c);
        uint64_t nt = cu64(&c), nkv = cu64(&c);
        (void)nt;
        if (ver >= 2 && ver <= 3 && nkv < 4096) {
            for (uint64_t i = 0; i < nkv; i++) {
                char *k = cstr(&c);
                if (!k || !have(&c, 4)) { free(k); break; }
                uint32_t t = cu32(&c);
                if (strcmp(k, "general.architecture") == 0 && t == 8) {
                    char *v = cstr(&c);
                    free(k);
                    if (!v) break;
                    snprintf(out, cap, "%s", v);
                    free(v);
                    rc = 0;
                    break;
                }
                free(k);
                if (skip_kv_value(&c, t) != 0) break;
            }
        }
    }
    munmap(map, sz);
    return rc;
}

const char *gguf_str(gguf_file *g, const char *key, const char *def) {
    gguf_kv *kv = gguf_find_kv(g, key);
    return (kv && kv->str) ? kv->str : def;
}
