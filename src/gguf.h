#pragma once
#include <stdint.h>
#include <stddef.h>

typedef struct {
    char *name;
    uint32_t ndim;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;
    void *data;
} gguf_tensor;

typedef struct {
    char *key;
    uint32_t type;      /* 8=string, 9=array, else scalar */
    uint32_t etype;     /* array element type */
    uint64_t n;         /* array element count */
    uint64_t u64;       /* scalar integer value */
    double f64;         /* scalar float value */
    char *str;          /* scalar string value */
    void *data;         /* numeric array copy, or char** for string arrays */
} gguf_kv;

typedef struct {
    uint8_t *map;
    size_t size;
    void **maps;
    size_t *map_sizes;
    int n_maps;
    uint64_t n_tensors, n_kv;
    gguf_tensor *tensors;
    gguf_kv *kvs;
    size_t data_off;
} gguf_file;

int gguf_open(gguf_file *g, const char *path);
/* Read only general.architecture (cheap model-type dispatch). */
int gguf_peek_arch(const char *path, char *out, size_t cap);
/* Append the tensor table (and mmap) of another GGUF shard / sidecar file.
   Metadata is taken from the first file; all tensors are searchable by name. */
int gguf_add_shard(gguf_file *g, const char *path);
void gguf_close(gguf_file *g);
gguf_tensor *gguf_find(gguf_file *g, const char *name);
gguf_kv *gguf_find_kv(gguf_file *g, const char *key);
uint64_t gguf_u64(gguf_file *g, const char *key, uint64_t def);
float gguf_f32(gguf_file *g, const char *key, float def);
const char *gguf_str(gguf_file *g, const char *key, const char *def);
