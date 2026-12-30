#pragma once
#include "engine.h"
#include <stdint.h>

typedef struct {
    const char *host;        /* default "127.0.0.1" */
    int port;                /* default 8080 */
    const char *model_name;  /* reported model id */
    int64_t model_bytes;     /* all files of the model on disk */
    const char *model_size, *model_quant;   /* such as "35B-A3B" and "IQ1_S" */
    const char *cache_dir;   /* conversations are kept here; NULL = not kept */
    int64_t cache_bytes; uint64_t model_id;   /* model_id changes with the model file */
    int think;               /* default thinking mode (0=off, 1=high) */
    float default_temp;
    int default_top_k;
    float default_top_p;
    float default_rep_pen;
    int default_max_tokens;
} server_opts;

int fold8_serve(engine *e, const server_opts *o);
