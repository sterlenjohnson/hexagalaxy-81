#pragma once
/* Growing strings and a small JSON reader and writer, for the server */
#include <stdarg.h>
#include <stddef.h>
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} sb_t;
void sb_init(sb_t *s);
void sb_free(sb_t *s);
void sb_append_mem(sb_t *s, const char *p, size_t n);
void sb_append(sb_t *s, const char *p);
void sb_append_char(sb_t *s, char c);
void sb_printf(sb_t *s, const char *fmt, ...);
void sb_json_str(sb_t *s, const char *p, size_t n);
void sb_json_cstr(sb_t *s, const char *p);

typedef enum {
    J_NULL = 0,
    J_BOOL,
    J_NUM,
    J_STR,
    J_ARR,
    J_OBJ
} jtype_t;

typedef struct jval jval_t;
struct jval {
    jtype_t type;
    int b;
    double num;
    char *num_text;                 /* original JSON number, when parsed; NULL for a computed value */
    char *str;
    size_t slen;
    char **keys;
    jval_t **items;
    size_t count;
    size_t cap;
};
void j_free(jval_t *v);
jval_t *j_parse(const char *s, size_t len);
jval_t *j_get(const jval_t *o, const char *k);
const char *j_str(const jval_t *o, const char *k, const char *def);
double j_num(const jval_t *o, const char *k, double def);
int j_int(const jval_t *o, const char *k, int def);
int j_bool(const jval_t *o, const char *k, int def);
void sb_jval_dump(sb_t *s, const jval_t *v);
