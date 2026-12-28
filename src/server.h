#pragma once
#include "qwen4.h"

typedef struct {
    const char *host;        /* default "127.0.0.1" */
    int port;                /* default 8080 */
    const char *model_name;  /* reported model id */
    const char *model_path;
    int64_t model_bytes;     /* all files of the model on disk */
    int think;               /* default thinking mode (0=off, 1=high) */
    int no_mtp_spec;
    float default_temp;
    int default_top_k;
    float default_top_p;
    float default_rep_pen;
    int default_max_tokens;
} server_opts;

int fold8_serve(qwen4_model *m, const server_opts *o);
