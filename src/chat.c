/* Chat: the messages of an API request written in the model's own prompt format, and a
 * reply split into thinking, text and tool calls. */
#define _GNU_SOURCE
#include "chat.h"
#include "media.h"
#define DORY_RULES "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/* one picture or sound of a message, base64 (or a data: URL). Addresses are not fetched. */
static void sb_append_media(sb_t *s, const char *b64, int sound) {
    const char *c = b64 && !strncmp(b64, "data:", 5) ? strchr(b64, ',') : NULL; char *t = NULL; unsigned char *d = NULL;
    if (c) b64 = c + 1;
    if (b64 && *b64 && (c || !strstr(b64, "://"))) { size_t n = media_base64(b64, strlen(b64), &d); if (n) t = sound ? media_sound("recording", d, n) : media_picture("picture", d, n); }
    sb_append(s, t ? t : sound ? "[a sound recording that could not be read]\n" : "[a picture that could not be read]\n"); free(t); free(d);
}
static void sb_append_user_text(sb_t *s, const char *p, size_t n) {
    /* Strip in-band media sentinel control bytes (0x01/0x02) from untrusted user text. */
    size_t start = 0;
    for (size_t i = 0; i < n; i++) {
        if (p[i] == '\x01' || p[i] == '\x02') {
            if (i > start) sb_append_mem(s, p + start, i - start);
            start = i + 1;
        }
    }
    if (n > start) sb_append_mem(s, p + start, n - start);
}
static void sb_append_content_val(sb_t *s, const jval_t *c) {
    if (!c) return;
    if (c->type == J_STR) {
        sb_append_user_text(s, c->str, c->slen);
    } else if (c->type == J_ARR) {
        for (size_t i = 0; i < c->count; i++) {
            const jval_t *it = c->items[i];
            if (!it) continue;
            if (it->type == J_STR) sb_append_user_text(s, it->str, it->slen);
            else if (it->type == J_OBJ) {
                const char *tp = j_str(it, "type", "");
                if (strcmp(tp, "text") == 0) {
                    const jval_t *tx = j_get(it, "text");
                    if (tx && tx->type == J_STR) sb_append_user_text(s, tx->str, tx->slen);
                } else if (strcmp(tp, "tool_result") == 0) {
                    const jval_t *rc = j_get(it, "content");
                    sb_append_content_val(s, rc);
                } else if (!strcmp(tp, "image_url") || !strcmp(tp, "input_image")) {
                    const jval_t *u = j_get(it, "image_url"); sb_append_media(s, u && u->type == J_OBJ ? j_str(u, "url", "") : j_str(it, "image_url", ""), 0);
                } else if (!strcmp(tp, "image") || !strcmp(tp, "audio")) {
                    const jval_t *u = j_get(it, "source"); sb_append_media(s, u ? j_str(u, "data", "") : j_str(it, "data", ""), tp[0] == 'a');
                } else if (!strcmp(tp, "input_audio")) {
                    const jval_t *u = j_get(it, "input_audio"); sb_append_media(s, u ? j_str(u, "data", "") : "", 1);
                }
            }
        }
    } else if (c->type == J_OBJ) {
        sb_jval_dump(s, c);
    }
}

/* ---------- one message list for the OpenAI, Anthropic and Ollama formats ---------- */
enum { SYS, USER, BOT, TOOL };
typedef struct { const char *id, *name; const jval_t *args; } call_t;
typedef struct { int role, n_calls; sb_t text, think; call_t *calls; const char *name; } msg_t;      /* name: function a TOOL message answers */
typedef struct { msg_t *m; int n; } msgs_t;

static msg_t *msg_add(msgs_t *l, int role) {
    msg_t *p = (msg_t *)realloc(l->m, (size_t)(l->n + 1) * sizeof *p); if (!p) abort();
    l->m = p; p += l->n++; memset(p, 0, sizeof *p); p->role = role;
    sb_init(&p->text); sb_append(&p->text, ""); sb_init(&p->think); sb_append(&p->think, "");
    return p;
}
static void msg_call(msg_t *m, const char *id, const char *name, const jval_t *args) {
    call_t *c = (call_t *)realloc(m->calls, (size_t)(m->n_calls + 1) * sizeof *c); if (!c) abort();
    m->calls = c; c[m->n_calls++] = (call_t){ id, name, args };
}
static void msgs_free(msgs_t *l) {
    for (int i = 0; i < l->n; i++) { sb_free(&l->m[i].text); sb_free(&l->m[i].think); free(l->m[i].calls); }
    free(l->m);
}
/* the function whose call has this id */
static const char *call_name(const msgs_t *l, const char *id) {
    if (id) for (int i = l->n - 1; i >= 0; i--) for (int k = 0; k < l->m[i].n_calls; k++) if (l->m[i].calls[k].id && !strcmp(l->m[i].calls[k].id, id)) return l->m[i].calls[k].name;
    return NULL;
}
static int is_type(const jval_t *b, const char *t) { return b && b->type == J_OBJ && !strcmp(j_str(b, "type", ""), t); }

static msgs_t msgs_read(const jval_t *sys, const jval_t *msgs) {
    msgs_t l = { 0 };
    if (sys) sb_append_content_val(&msg_add(&l, SYS)->text, sys);
    for (size_t i = 0; msgs && msgs->type == J_ARR && i < msgs->count; i++) {
        const jval_t *m = msgs->items[i];
        if (!m || m->type != J_OBJ) continue;
        const char *role = j_str(m, "role", "user"); const jval_t *c = j_get(m, "content");
        if (!strcmp(role, "system") || !strcmp(role, "developer")) sb_append_content_val(&msg_add(&l, SYS)->text, c);
        else if (!strcmp(role, "tool")) {
            const char *n = call_name(&l, j_str(m, "tool_call_id", NULL)); if (!n) n = j_str(m, "name", j_str(m, "tool_name", NULL));
            msg_t *t = msg_add(&l, TOOL); t->name = n; sb_append_content_val(&t->text, c);
        } else if (!strcmp(role, "user")) {
            int result = 0;
            if (c && c->type == J_ARR) for (size_t k = 0; k < c->count; k++) if (is_type(c->items[k], "tool_result")) result = 1;
            if (!result) {
                msg_t *u = msg_add(&l, USER); const jval_t *im = j_get(m, "images");           /* Ollama */
                if (im && im->type == J_ARR) for (size_t k = 0; k < im->count; k++) if (im->items[k] && im->items[k]->type == J_STR) sb_append_media(&u->text, im->items[k]->str, 0);
                sb_append_content_val(&u->text, c);
            } else for (size_t k = 0; k < c->count; k++) {                                     /* Anthropic keeps tool results in user messages */
                const jval_t *b = c->items[k];
                if (is_type(b, "tool_result")) {
                    const char *n = call_name(&l, j_str(b, "tool_use_id", NULL));
                    msg_t *t = msg_add(&l, TOOL); t->name = n; sb_append_content_val(&t->text, j_get(b, "content"));
                } else if (is_type(b, "text") || is_type(b, "image") || is_type(b, "image_url") || is_type(b, "input_audio")) {
                    const jval_t one = { .type = J_ARR, .items = (jval_t **)&c->items[k], .count = 1 };
                    sb_append_content_val(&msg_add(&l, USER)->text, &one);
                }
            }
        } else if (!strcmp(role, "assistant")) {
            msg_t *a = msg_add(&l, BOT);
            const char *rc = j_str(m, "reasoning_content", NULL); if (!rc) rc = j_str(m, "thinking", NULL); if (!rc) rc = j_str(m, "reasoning", NULL);
            if (rc) sb_append(&a->think, rc);
            if (c && c->type == J_STR) sb_append_mem(&a->text, c->str, c->slen);
            else if (c && c->type == J_ARR) for (size_t k = 0; k < c->count; k++) {
                const jval_t *b = c->items[k];
                if (is_type(b, "thinking")) sb_append(&a->think, j_str(b, "thinking", ""));
                else if (is_type(b, "text")) sb_append(&a->text, j_str(b, "text", ""));
                else if (is_type(b, "tool_use")) msg_call(a, j_str(b, "id", NULL), j_str(b, "name", ""), j_get(b, "input"));
            }
            const jval_t *tcs = j_get(m, "tool_calls");
            if (tcs && tcs->type == J_ARR) for (size_t k = 0; k < tcs->count; k++) {
                const jval_t *tc = tcs->items[k], *fn; if (!tc || tc->type != J_OBJ) continue;
                fn = j_get(tc, "function"); if (!fn || fn->type != J_OBJ) fn = tc;
                msg_call(a, j_str(tc, "id", NULL), j_str(fn, "name", ""), j_get(fn, "arguments"));
            }
        }
    }
    return l;
}

static char *trim_dup(const char *p, size_t n) {
    while (n > 0 && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) { p++; n--; }
    while (n > 0 && (p[n - 1] == ' ' || p[n - 1] == '\t' || p[n - 1] == '\n' || p[n - 1] == '\r')) n--;
    char *r = (char *)malloc(n + 1);
    if (!r) abort();
    if (n > 0) memcpy(r, p, n);
    r[n] = '\0';
    return r;
}
static int is_valid_json_value(const char *s, size_t n) {
    if (n == 0) return 0;
    jval_t *v = j_parse(s, n);
    if (!v) return 0;
    j_free(v);
    return 1;
}

/* JSON as the templates write it: Python's json.dumps, with ", " and ": " unless `tight` */
static int by_key(const void *a, const void *b, void *o) { const jval_t *v = o; return strcmp(v->keys[*(const size_t *)a], v->keys[*(const size_t *)b]); }
static int by_key_nocase(const void *a, const void *b, void *o) { const jval_t *v = o; return strcasecmp(v->keys[*(const size_t *)a], v->keys[*(const size_t *)b]); }
/* order in which to write the keys of an object; free() it */
static size_t *key_order(const jval_t *v, int (*cmp)(const void *, const void *, void *)) {
    size_t *ix = malloc(sizeof *ix * (v->count + 1)); if (!ix) abort();
    for (size_t i = 0; i < v->count; i++) ix[i] = i;
    if (cmp) for (size_t i = 1; i < v->count; i++) for (size_t j = i; j && cmp(&ix[j - 1], &ix[j], (void *)v) > 0; j--) { size_t t = ix[j]; ix[j] = ix[j - 1]; ix[j - 1] = t; }
    return ix;
}
static void dump(sb_t *s, const jval_t *v, int tight, int sorted) {
    if (!v || (v->type != J_ARR && v->type != J_OBJ)) { sb_jval_dump(s, v); return; }
    const int obj = v->type == J_OBJ; size_t *ix = obj ? key_order(v, sorted ? by_key : NULL) : NULL;
    sb_append_char(s, obj ? '{' : '[');
    for (size_t i = 0; i < v->count; i++) {
        const size_t k = obj ? ix[i] : i;
        if (i) sb_append(s, tight ? "," : ", ");
        if (obj) { sb_json_cstr(s, v->keys[k]); sb_append(s, tight ? ":" : ": "); }
        dump(s, v->items[k], tight, sorted);
    }
    sb_append_char(s, obj ? '}' : ']'); free(ix);
}
static void put(sb_t *s, const char *a, const char *b, const char *c) { sb_append(s, a); sb_append(s, b ? b : ""); sb_append(s, c); }
/* text without white space around it */
static void put_trim(sb_t *s, const char *p) { char *t = trim_dup(p, strlen(p)); sb_append(s, t); free(t); }
/* arguments of a call as an object; *own is to be freed */
static const jval_t *call_args(const jval_t *a, jval_t **own) {
    *own = NULL; if (a && a->type == J_STR) a = *own = j_parse(a->str, a->slen);
    return a && a->type == J_OBJ ? a : NULL;
}
/* name, description and parameters of tool i, in any of the three API formats */
typedef struct { const jval_t *all, *fn, *par; const char *name, *desc; } tool_t;
static int tool_at(const jval_t *tools, size_t i, tool_t *t) {
    t->all = tools->items[i]; if (!t->all || t->all->type != J_OBJ) return 0;
    t->fn = j_get(t->all, "function"); if (!t->fn || t->fn->type != J_OBJ) t->fn = t->all;
    t->name = j_str(t->fn, "name", ""); t->desc = j_str(t->fn, "description", "");
    t->par = j_get(t->fn, "parameters"); if (!t->par) t->par = j_get(t->fn, "input_schema");
    if (t->par && t->par->type != J_OBJ) t->par = NULL;
    return 1;
}
static size_t n_tools(const jval_t *tools) { return tools && tools->type == J_ARR ? tools->count : 0; }
static int last_user(const msgs_t *l) { int u = -1; for (int i = 0; i < l->n; i++) if (l->m[i].role == USER) u = i; return u; }

/* ---------- Qwen4 ---------- */
static void call_xml(sb_t *s, const char *name, const jval_t *args) {
    jval_t *own; const jval_t *a = call_args(args, &own);
    put(s, "<tool_call>\n<function=", name, ">\n");
    for (size_t i = 0; a && i < a->count; i++) {
        put(s, "<parameter=", a->keys[i], ">\n");
        const jval_t *v = a->items[i]; if (v && v->type == J_STR) sb_append_mem(s, v->str, v->slen); else dump(s, v, 0, 0);
        sb_append(s, "\n</parameter>\n");
    }
    j_free(own); sb_append(s, "</function>\n</tool_call>");
}
static void qwen_prompt(sb_t *s, const msgs_t *l, const jval_t *tools, int think, chat_fmt *f) {
    sb_printf(s, "<|im_start|>system\nReasoning effort is set to %s.", think ? "high" : "off");
    if (n_tools(tools)) {
        sb_append(s, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                     "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        tool_t t;
        for (size_t i = 0; i < n_tools(tools); i++) if (tool_at(tools, i, &t)) {
            if (j_get(t.fn, "input_schema")) {                       /* Anthropic */
                sb_append(s, "{\"type\": \"function\", \"function\": {\"name\": "); sb_json_cstr(s, t.name);
                if (*t.desc) { sb_append(s, ", \"description\": "); sb_json_cstr(s, t.desc); }
                sb_append(s, ", \"parameters\": "); dump(s, t.par, 0, 0); sb_append(s, "}}");
            } else if (t.fn != t.all && !strcmp(j_str(t.all, "type", ""), "function")) dump(s, t.all, 0, 0);
            else { sb_append(s, "{\"type\": \"function\", \"function\": "); dump(s, t.fn, 0, 0); sb_append(s, "}"); }
            sb_append_char(s, '\n');
        }
        sb_append(s, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
                     "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    sb_append(s, "<|im_end|>\n");
    for (int i = 0; i < l->n; i++) {
        const msg_t *m = &l->m[i];
        if (m->role != SYS && !f->head) f->head = s->len;
        static const char *const role[] = { "system", "user", "assistant", "tool" };
        put(s, "<|im_start|>", role[m->role], "\n");
        if (m->role == BOT) { sb_append(s, "<think>"); put_trim(s, m->think.data); sb_append(s, "</think>"); put_trim(s, m->text.data); }
        else sb_append(s, m->text.data);
        for (int k = 0; k < m->n_calls; k++) call_xml(s, m->calls[k].name, m->calls[k].args);
        sb_append(s, m->role == TOOL ? "\n<|im_end|>\n" : "<|im_end|>\n");
    }
    sb_append(s, think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
}

/* ---------- Dory 2.0 ---------- */
/* keys of a schema that have no line of their own */
static void dory_extra(sb_t *s, const jval_t *o, const char *const *known) {
    for (size_t i = 0; o && o->type == J_OBJ && i < o->count; i++) {
        int k = 0; while (known[k] && strcmp(known[k], o->keys[i])) k++;
        if (known[k]) continue;
        const jval_t *v = o->items[i]; put(s, "\n<", o->keys[i], ">");
        if (v->type == J_STR) sb_append(s, v->str); else if (v->type == J_BOOL) sb_append(s, v->b ? "True" : "False"); else if (v->type == J_NULL) sb_append(s, "None"); else dump(s, v, 0, 0);
        put(s, "</", o->keys[i], ">");
    }
}
static void dory_tools(sb_t *s, const jval_t *tools) {
    static const char *const kp[] = { "name", "type", "description", "enum", NULL }, *const ks[] = { "type", "properties", "required", NULL }, *const kt[] = { "type", "name", "description", "parameters", "input_schema", NULL };
    sb_append(s, "# Tools\n\nYou have access to the following functions:\n\n<tools>"); tool_t t;
    for (size_t i = 0; i < n_tools(tools); i++) if (tool_at(tools, i, &t)) {
        put(s, "\n<function>\n<name>", t.name, "</name>");
        if (*t.desc) { sb_append(s, "\n<description>"); put_trim(s, t.desc); sb_append(s, "</description>"); }
        sb_append(s, "\n<parameters>");
        const jval_t *pr = t.par ? j_get(t.par, "properties") : NULL, *v;
        for (size_t k = 0; pr && pr->type == J_OBJ && k < pr->count; k++) {
            const jval_t *f = pr->items[k]; put(s, "\n<parameter>\n<name>", pr->keys[k], "</name>");
            if ((v = j_get(f, "type"))) { sb_append(s, "\n<type>"); if (v->type == J_STR) sb_append(s, v->str); else dump(s, v, 0, 0); sb_append(s, "</type>"); }
            if ((v = j_get(f, "description")) && v->type == J_STR) { sb_append(s, "\n<description>"); put_trim(s, v->str); sb_append(s, "</description>"); }
            if ((v = j_get(f, "enum"))) { sb_append(s, "\n<enum>"); dump(s, v, 0, 0); sb_append(s, "</enum>"); }
            dory_extra(s, f, kp); sb_append(s, "\n</parameter>");
        }
        dory_extra(s, t.par, ks);
        if (t.par && (v = j_get(t.par, "required"))) { sb_append(s, "\n<required>"); dump(s, v, 0, 0); sb_append(s, "</required>"); }
        sb_append(s, "\n</parameters>"); dory_extra(s, t.fn, kt); sb_append(s, "\n</function>");
    }
    sb_append(s, "\n</tools>" DORY_RULES);
}
static void dory_prompt(sb_t *s, const msgs_t *l, const jval_t *tools, int think, chat_fmt *f) {
    int i = 0; const int lu = last_user(l);
    sb_append(s, "<|im_start|>system\n");
    if (l->n && l->m[0].role == SYS) sb_append(s, l->m[i++].text.data);
    if (n_tools(tools)) { if (i && l->m[0].text.len) sb_append(s, "\n\n"); dory_tools(s, tools); }
    sb_append(s, "<|im_end|>\n");
    for (; i < l->n; i++) {
        const msg_t *m = &l->m[i];
        if (m->role != SYS && !f->head) f->head = s->len;
        if (m->role == TOOL) {
            if (!i || l->m[i - 1].role != TOOL) sb_append(s, "<|im_start|>user\n");
            put(s, "<tool_response>\n", m->text.data, "\n</tool_response>\n");
            if (i + 1 == l->n || l->m[i + 1].role != TOOL) sb_append(s, "<|im_end|>\n");
        } else if (m->role == BOT) {
            sb_t c; sb_init(&c);
            if (i > lu && m->think.len) put(&c, "<think>\n", m->think.data, "</think>"); else sb_append(&c, "<think></think>");
            sb_append(&c, m->text.data); sb_append(s, "<|im_start|>assistant\n"); put_trim(s, c.data); sb_free(&c);
            if (m->n_calls) sb_append(s, "\n");
            for (int k = 0; k < m->n_calls; k++) { call_xml(s, m->calls[k].name, m->calls[k].args); sb_append(s, "\n"); }
            sb_append(s, "<|im_end|>\n");
        } else { put(s, "<|im_start|>", m->role == SYS ? "system" : "user", "\n"); put(s, m->text.data, "", "<|im_end|>\n"); }
    }
    sb_append(s, think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think></think>");
}

/* ---------- Gemma 4: tools and calls in its own notation, strings between <|"|> ---------- */
#define GQ "<|\"|>"
static void gem_str(sb_t *s, const char *p) { put(s, GQ, p, GQ); }
static void gem_upper(sb_t *s, const char *p) { sb_append(s, GQ); for (; *p; p++) sb_append_char(s, *p >= 'a' && *p <= 'z' ? (char)(*p - 32) : *p); sb_append(s, GQ); }
static void gem_arg(sb_t *s, const jval_t *v, int quote_keys) {
    if (v && v->type == J_STR) gem_str(s, v->str);
    else if (v && v->type == J_OBJ) {
        size_t *ix = key_order(v, by_key_nocase); sb_append_char(s, '{');
        for (size_t i = 0; i < v->count; i++) { if (i) sb_append_char(s, ','); if (quote_keys) gem_str(s, v->keys[ix[i]]); else sb_append(s, v->keys[ix[i]]); sb_append_char(s, ':'); gem_arg(s, v->items[ix[i]], quote_keys); }
        sb_append_char(s, '}'); free(ix);
    } else if (v && v->type == J_ARR) { sb_append_char(s, '['); for (size_t i = 0; i < v->count; i++) { if (i) sb_append_char(s, ','); gem_arg(s, v->items[i], quote_keys); } sb_append_char(s, ']'); }
    else sb_jval_dump(s, v);
}
/* the type of a schema; of ["string", "null"] the part that is not null */
static const char *type_of(const jval_t *v) {
    const jval_t *t = v ? j_get(v, "type") : NULL;
    if (t && t->type == J_ARR) for (size_t i = 0; i < t->count; i++) if (t->items[i]->type == J_STR && strcmp(t->items[i]->str, "null")) return t->items[i]->str;
    return t && t->type == J_STR ? t->str : "";
}
static void gem_required(sb_t *s, const jval_t *r) { sb_append(s, "required:["); for (size_t i = 0; i < r->count; i++) { if (i) sb_append_char(s, ','); gem_str(s, r->items[i]->type == J_STR ? r->items[i]->str : ""); } sb_append_char(s, ']'); }
static int filled(const jval_t *v, jtype_t t) { return v && v->type == t && (t == J_STR ? v->slen > 0 : v->count > 0); }
static void gem_params(sb_t *s, const jval_t *o, int filter) {
    static const char *const std[] = { "description", "type", "properties", "required", "nullable" };
    size_t *ix = key_order(o, by_key_nocase); int first = 1;
    for (size_t i = 0; i < o->count; i++) {
        const char *key = o->keys[ix[i]]; const jval_t *v = o->items[ix[i]], *x; int skip = v->type != J_OBJ, more = 0;
        for (int k = 0; filter && k < 5; k++) if (!strcmp(key, std[k])) skip = 1;
        if (skip) continue;
#define NEXT() do { if (more) sb_append_char(s, ','); more = 1; } while (0)
        const char *t = type_of(v); if (!first) sb_append_char(s, ','); first = 0; put(s, "", key, ":{");
        if (filled(x = j_get(v, "description"), J_STR)) { NEXT(); sb_append(s, "description:"); gem_str(s, x->str); }
        if (!strcasecmp(t, "string") && filled(x = j_get(v, "enum"), J_ARR)) { NEXT(); sb_append(s, "enum:"); gem_arg(s, x, 1); }
        if (!strcasecmp(t, "array") && filled(x = j_get(v, "items"), J_OBJ)) {
            NEXT(); sb_append(s, "items:{"); size_t *jx = key_order(x, by_key_nocase); int f = 1;
            for (size_t j = 0; j < x->count; j++) {
                const char *n = x->keys[jx[j]]; const jval_t *w = x->items[jx[j]]; if (w->type == J_NULL) continue;
                if (!f) sb_append_char(s, ','); f = 0;
                if (!strcmp(n, "properties")) { sb_append(s, "properties:{"); if (w->type == J_OBJ) gem_params(s, w, 0); sb_append_char(s, '}'); }
                else if (!strcmp(n, "required") && w->type == J_ARR) gem_required(s, w);
                else if (!strcmp(n, "type")) { sb_append(s, "type:"); gem_upper(s, type_of(x)); }
                else { put(s, "", n, ":"); gem_arg(s, w, 1); }
            }
            sb_append_char(s, '}'); free(jx);
        }
        if (j_bool(v, "nullable", 0)) { NEXT(); sb_append(s, "nullable:true"); }
        if (!strcasecmp(t, "object")) {
            NEXT(); sb_append(s, "properties:{"); x = j_get(v, "properties"); if (x && x->type == J_OBJ) gem_params(s, x, 0); else gem_params(s, v, 1); sb_append_char(s, '}');
            if (filled(x = j_get(v, "required"), J_ARR)) { NEXT(); gem_required(s, x); }
        }
        NEXT(); sb_append(s, "type:"); gem_upper(s, t); sb_append_char(s, '}');
#undef NEXT
    }
    free(ix);
}
/* a reply that is sent back may still contain its thinking */
static void gem_reply(sb_t *s, const char *p) {
    sb_t t; sb_init(&t); sb_append(&t, "");
    for (const char *e; *p; p = e) {
        const char *a = strstr(p, "<|channel>"), *z = strstr(p, "<channel|>"); const size_t n = z ? (size_t)(z - p) : strlen(p);
        sb_append_mem(&t, p, a && a < p + n ? (size_t)(a - p) : n); e = z ? z + 10 : p + n;
    }
    put_trim(s, t.data); sb_free(&t);
}
static void gem_prompt(sb_t *s, const msgs_t *l, const jval_t *tools, int think, chat_fmt *f) {
    int i = 0; const int sys = l->n && l->m[0].role == SYS, lu = last_user(l); enum { NONE, CALL, RESULT } prev = NONE; int prev_bot = 0;
    sb_append(s, "<bos>");
    if (think || sys || n_tools(tools)) {
        sb_append(s, think ? "<|turn>system\n<|think|>\n" : "<|turn>system\n");
        if (sys) put_trim(s, l->m[i++].text.data);
        tool_t t;
        for (size_t k = 0; k < n_tools(tools); k++) if (tool_at(tools, k, &t)) {
            put(s, "<|tool>declaration:", t.name, "{description:"); gem_str(s, t.desc);
            if (filled(t.par, J_OBJ)) {
                sb_append(s, ",parameters:{"); const jval_t *x;
                if (filled(x = j_get(t.par, "properties"), J_OBJ)) { sb_append(s, "properties:{"); gem_params(s, x, 0); sb_append(s, "},"); }
                if (filled(x = j_get(t.par, "required"), J_ARR)) { gem_required(s, x); sb_append_char(s, ','); }
                sb_append(s, "type:"); gem_upper(s, *type_of(t.par) ? type_of(t.par) : "object"); sb_append_char(s, '}');
            }
            sb_append(s, "}<tool|>");
        }
        sb_append(s, "<turn|>\n");
    }
    for (; i < l->n; i++) {
        const msg_t *m = &l->m[i]; if (m->role == TOOL) continue;            /* written with its call */
        if (m->role != SYS && !f->head) f->head = s->len;
        const int bot = m->role == BOT; int k = i + 1; prev = NONE;
        if (!bot || !prev_bot) put(s, "<|turn>", bot ? "model" : m->role == SYS ? "system" : "user", "\n");
        if (bot && i > lu && m->think.len) put(s, "<|channel>thought\n", m->think.data, "\n<channel|>");
        /* 12B starts replies without thinking with an empty thought. The template leaves it out of old
         * replies; keeping it makes the text equal to what the model has read, so nothing is read twice. */
        else if (bot && !prev_bot && f->empty_thought && !think) sb_append(s, "<|channel>thought\n<channel|>");
        for (int c = 0; c < m->n_calls; c++) {
            jval_t *own; const jval_t *a = call_args(m->calls[c].args, &own); sb_t t; sb_init(&t); gem_arg(&t, a, 0);
            put(s, "<|tool_call>call:", m->calls[c].name, a ? t.data : "{}"); sb_append(s, "<tool_call|>"); sb_free(&t); j_free(own); prev = CALL;
        }
        for (; m->n_calls && k < l->n && l->m[k].role == TOOL; k++) {
            put(s, "<|tool_response>response:", l->m[k].name ? l->m[k].name : "unknown", "{value:"); gem_str(s, l->m[k].text.data); sb_append(s, "}<tool_response|>"); prev = RESULT;
        }
        const size_t before = s->len; if (bot) gem_reply(s, m->text.data); else put_trim(s, m->text.data);
        const int has = s->len > before; while (k < l->n && l->m[k].role == TOOL) k++;
        const int next_bot = k < l->n && l->m[k].role == BOT;
        if (prev == CALL) sb_append(s, "<|tool_response>");
        else if (bot && next_bot) { }
        else if (!(prev == RESULT && !has && k >= l->n)) sb_append(s, "<turn|>\n");
        prev_bot = bot;
    }
    if (prev == NONE) { sb_append(s, "<|turn>model\n"); if (!think && f->empty_thought) sb_append(s, "<|channel>thought\n<channel|>"); }
    else if (prev == RESULT && think) { sb_append(s, "<|channel>thought\n"); f->in_think = 1; }
}

/* ---------- Inkling 2 ---------- */
static void ink_user(sb_t *s, const char *p) {
    static const char pic[] = "<|message_user|><|content_image|>\x01", end[] = "<|end_message|>";    /* media_picture() writes a whole message */
    const int any = strstr(p, pic) != NULL;
    do {
        const char *a = strstr(p, pic), *z = a ? strstr(a, end) : NULL; const size_t n = a ? (size_t)(a - p) : strlen(p);
        if (n || !any) { sb_append(s, "<|message_user|><|content_text|>"); sb_append_mem(s, p, n); sb_append(s, end); }
        p += n; if (z) { sb_append_mem(s, a, (size_t)(z - a) + sizeof end - 1); p = z + sizeof end - 1; } else break;
    } while (*p);
}
static void ink_prompt(sb_t *s, const msgs_t *l, const jval_t *tools, int think, chat_fmt *f) {
    if (n_tools(tools)) {
        sb_append(s, "<|message_system|>tool_declare<|content_xml|>["); tool_t t;
        for (size_t i = 0, n = 0; i < n_tools(tools); i++) if (tool_at(tools, i, &t)) {
            if (n++) sb_append_char(s, ',');
            sb_append(s, "{\"description\":"); sb_json_cstr(s, t.desc); sb_append(s, ",\"name\":"); sb_json_cstr(s, t.name);
            sb_append(s, ",\"parameters\":"); if (t.par) dump(s, t.par, 1, 1); else sb_append(s, "{}"); sb_append(s, ",\"type\":\"function\"}");
        }
        sb_append(s, "]<|end_message|>");
    }
    int effort = 0;
    for (int i = 0; i <= l->n; i++) {
        const msg_t *m = &l->m[i];
        if (!effort && (i == l->n || m->role != SYS)) { put(s, "<|message_system|><|content_text|>Thinking effort level: ", think ? "0.9" : "0", "<|end_message|>"); effort = 1; f->head = s->len; }
        if (i == l->n) break;
        if (m->role == SYS) put(s, "<|message_system|><|content_text|>", m->text.data, "<|end_message|>");
        else if (m->role == USER) ink_user(s, m->text.data);
        else if (m->role == TOOL) { put(s, "<|message_tool|>", m->name, "<|content_text|>"); put(s, m->text.data, "", "<|end_message|>"); }
        else {
            if (m->think.len) put(s, "<|message_model|><|content_thinking|>", m->think.data, "<|end_message|>");
            if (m->text.len || (!m->n_calls && !m->think.len)) put(s, "<|message_model|><|content_text|>", m->text.data, "<|end_message|>");
            for (int k = 0; k < m->n_calls; k++) {
                jval_t *own; const jval_t *a = call_args(m->calls[k].args, &own);
                put(s, "<|message_model|>", m->calls[k].name, "<|content_invoke_tool_json|>{\"name\":"); sb_json_cstr(s, m->calls[k].name); sb_append(s, ",\"args\":{");
                size_t *ix = a ? key_order(a, by_key) : NULL;
                for (size_t j = 0; a && j < a->count; j++) { if (j) sb_append_char(s, ','); sb_json_cstr(s, a->keys[ix[j]]); sb_append_char(s, ':'); dump(s, a->items[ix[j]], 1, 0); }
                sb_append(s, "}}<|end_message|>"); free(ix); j_free(own);
            }
            sb_append(s, "<|content_model_end_sampling|>");
        }
    }
    /* without thinking or tools the reply is opened as plain text */
    if (!think && !n_tools(tools)) sb_append(s, "<|message_model|><|content_text|>");
}

char *chat_prompt(chat_fmt *f, const jval_t *sys, const jval_t *msgs, const jval_t *tools, int think) {
    msgs_t l = msgs_read(sys, msgs); sb_t s; sb_init(&s);
    if (f->note) {
        if (!l.n || l.m[0].role != SYS) { msg_add(&l, SYS); const msg_t t = l.m[l.n - 1]; memmove(l.m + 1, l.m, sizeof *l.m * (size_t)(l.n - 1)); l.m[0] = t; }
        else if (l.m[0].text.len) sb_append(&l.m[0].text, "\n\n");
        sb_append(&l.m[0].text, f->note); f->note = NULL;
    }
    f->head = 0;
    f->in_think = think && (f->kind == CHAT_QWEN || f->kind == CHAT_DORY);
    if (f->kind == CHAT_GEMMA) gem_prompt(&s, &l, tools, think, f); else if (f->kind == CHAT_DORY) dory_prompt(&s, &l, tools, think, f);
    else if (f->kind == CHAT_INKLING) ink_prompt(&s, &l, tools, think, f); else qwen_prompt(&s, &l, tools, think, f);
    msgs_free(&l);
    return s.data;
}

char *chat_turn(const chat_fmt *f, int first, const char *system, const char *pics, const char *msg, int think) {
    sb_t s; sb_init(&s); const char *sys = system ? system : ""; if (!pics) pics = "";
    if (f->kind == CHAT_GEMMA) {
        if (!first) sb_append(&s, "<turn|>\n");
        else { sb_append(&s, "<bos>"); if (think || system) { put(&s, "<|turn>system\n", think ? "<|think|>\n" : "", sys); sb_append(&s, "<turn|>\n"); } }
        put(&s, "<|turn>user\n", pics, msg); put(&s, "<turn|>\n<|turn>model\n", !think && f->empty_thought ? "<|channel>thought\n<channel|>" : "", "");
    } else if (f->kind == CHAT_DORY) {
        if (first) put(&s, "<|im_start|>system\n", sys, "<|im_end|>\n"); else sb_append(&s, "<|im_end|>\n");
        put(&s, "<|im_start|>user\n", msg, "<|im_end|>\n<|im_start|>assistant\n"); sb_append(&s, think ? "<think>\n" : "<think></think>");
    } else {
        if (first && *sys) put(&s, "<|message_system|><|content_text|>", sys, "<|end_message|>");
        if (first) put(&s, "<|message_system|><|content_text|>Thinking effort level: ", think ? "0.9" : "0", "<|end_message|>");
        put(&s, pics, "<|message_user|><|content_text|>", msg); put(&s, "<|end_message|>", think ? "" : "<|message_model|><|content_text|>", "");
    }
    return s.data;
}

/* ---------- replies: every model's marks become <think> </think> <tool_call> </tool_call> ---------- */
void chat_json_advance(chat_json_state *s, const char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)p[i];
        if (!s->string) {
            if (c == '"') s->string = 1;
        } else if (s->escape) s->escape = 0;
        else if (c == '\\') s->escape = 1;
        else if (c == '"') s->string = 0;
    }
}

/* Find tag outside JSON strings, and also report a suffix which could become
 * tag when the next piece arrives.  The state is by value: searching does not
 * consume input.  This bounded form deliberately does not use strstr(). */
const char *chat_mark(const char *p, size_t n, const char *tag, int json_aware,
                      chat_json_state state, size_t *partial) {
    const size_t tl = strlen(tag);
    size_t hold = 0;
    chat_json_state q = state;
    for (size_t i = 0; i < n; i++) {
        if (!json_aware || !q.string) {
            if (n - i >= tl && !memcmp(p + i, tag, tl)) {
                if (partial) *partial = 0;
                return p + i;
            }
            const size_t left = n - i;
            if (left < tl && left > hold && !memcmp(p + i, tag, left)) hold = left;
        }
        if (json_aware) chat_json_advance(&q, p + i, 1);
    }
    if (partial) *partial = hold;
    return NULL;
}

enum { M_TEXT, M_HEAD, M_THINK, M_TOOL };
int chat_piece(chat_fmt *f, int id, char *out, int cap) {
    if (f->kind == CHAT_QWEN || f->kind == CHAT_DORY || id < 0 || id >= f->tok->n_vocab) return tok_decode((tokenizer *)f->tok, id, out, cap);
    const char *w = f->tok->tokens[id], *r = NULL;
    if (f->kind == CHAT_GEMMA) {
        if (!strcmp(w, "<|channel>")) { f->mode = M_HEAD; r = ""; }                 /* the channel's name follows, up to the line break */
        else if (!strcmp(w, "<channel|>")) { r = f->mode == M_HEAD ? "" : "</think>"; f->mode = M_TEXT; }
        else if (!strcmp(w, "<|tool_call>")) r = "<tool_call>";
        else if (!strcmp(w, "<tool_call|>")) r = "</tool_call>";
        else if (!strcmp(w, GQ)) r = GQ;
    } else if (!strncmp(w, "<|", 2)) {
        r = "";
        if (!strcmp(w, "<|message_model|>")) f->mode = M_HEAD;                     /* the name of a called tool may follow; the call repeats it */
        else if (!strcmp(w, "<|content_text|>")) f->mode = M_TEXT;
        else if (!strcmp(w, "<|content_thinking|>")) { f->mode = M_THINK; r = "<think>"; }
        else if (!strcmp(w, "<|content_invoke_tool_json|>")) { f->mode = M_TOOL; r = "<tool_call>"; }
        else if (!strcmp(w, "<|end_message|>")) { r = f->mode == M_THINK ? "</think>" : f->mode == M_TOOL ? "</tool_call>" : ""; f->mode = M_TEXT; }
    }
    if (r) { const int n = (int)strlen(r); if (n > cap) return 0; memcpy(out, r, (size_t)n); return n; }
    const int n = tok_decode((tokenizer *)f->tok, id, out, cap);
    if (f->mode != M_HEAD) return n;
    if (f->kind == CHAT_INKLING) return 0;
    if (n <= 0) return 0;
    const char *nl = memchr(out, '\n', (size_t)n); if (!nl) return 0;
    f->mode = M_TEXT;
    if (cap < 7) return 0;
    int k = (int)(out + n - nl - 1);
    if (k > cap - 7) k = cap - 7;
    if (k > 0) memmove(out + 7, nl + 1, (size_t)k);
    memcpy(out, "<think>", 7);
    return 7 + k;
}

/* the arguments of a Gemma call as JSON; NULL when they do not parse */
static const char *gem_json_depth(const char *p, const char *e, sb_t *o, int depth) {
    if (depth > 64) return NULL;
#define WS() while (p < e && (*p == ' ' || *p == '\n' || *p == '\t')) p++
    WS(); if (p >= e) return NULL;
    const size_t q = sizeof GQ - 1;
    if ((size_t)(e - p) >= q && !memcmp(p, GQ, q)) { const char *z = memmem(p + q, (size_t)(e - p) - q, GQ, q); if (!z) return NULL; sb_json_str(o, p + q, (size_t)(z - p) - q); return z + q; }
    if (*p == '{' || *p == '[') {
        const char close = *p == '{' ? '}' : ']'; sb_append_char(o, *p++); WS();
        for (int n = 0; p < e && *p != close; n++) {
            if (n) { if (*p++ != ',') return NULL; sb_append_char(o, ','); WS(); }
            if (close == '}') {
                if ((size_t)(e - p) >= q && !memcmp(p, GQ, q)) { if (!(p = gem_json_depth(p, e, o, depth + 1))) return NULL; WS(); if (p >= e || *p++ != ':') return NULL; }
                else { const char *c = memchr(p, ':', (size_t)(e - p)); if (!c) return NULL; char *k = trim_dup(p, (size_t)(c - p)); sb_json_cstr(o, k); free(k); p = c + 1; }
                sb_append_char(o, ':');
            }
            if (!(p = gem_json_depth(p, e, o, depth + 1))) return NULL;
            WS();
        }
        if (p >= e) return NULL;
        sb_append_char(o, close); return p + 1;
    }
    const char *z = p; while (z < e && !strchr(",]}", *z)) z++;
    char *v = trim_dup(p, (size_t)(z - p)); if (is_valid_json_value(v, strlen(v))) sb_append(o, v); else sb_json_cstr(o, v);
    free(v); return z;
#undef WS
}
static const char *gem_json(const char *p, const char *e, sb_t *o) {
    return gem_json_depth(p, e, o, 0);
}

/* ---------- parsed tool calls & thinking split ---------- */
static uint64_t call_seq;

void parsed_out_free(parsed_out_t *po) {
    sb_free(&po->thinking);
    sb_free(&po->text);
    for (size_t i = 0; i < po->n_tcs; i++) {
        free(po->tcs[i].name);
        free(po->tcs[i].args_json);
    }
    free(po->tcs);
    po->tcs = NULL;
    po->n_tcs = 0;
}




static void add_call(parsed_out_t *po, char *name, char *args) {
    po->tcs = (parsed_tc_t *)realloc(po->tcs, (po->n_tcs + 1) * sizeof(*po->tcs)); if (!po->tcs) abort();
    parsed_tc_t *d = &po->tcs[po->n_tcs++]; d->name = name; d->args_json = args;
    snprintf(d->id, sizeof(d->id), "call_%llu_%zu", (unsigned long long)call_seq, po->n_tcs);
}
static void parse_tool_calls_from_text(const char *src, size_t len, parsed_out_t *po) {
    const char *p = src;
    const char *end = src + len;
    call_seq++;
    while (p < end) {
        const char *tc = strstr(p, "<tool_call>");
        if (!tc || tc >= end) {
            sb_append_mem(&po->text, p, (size_t)(end - p));
            break;
        }
        sb_append_mem(&po->text, p, (size_t)(tc - p));
        const char *te = strstr(tc + 11, "</tool_call>");
        if (!te || te > end) {
            /* Incomplete tool_call block: stop here (keep text before it) */
            break;
        }
        const char *blk = tc + 11;
        const char *fn = strstr(blk, "<function="), *br = !strncmp(blk, "call:", 5) ? memchr(blk, '{', (size_t)(te - blk)) : NULL;
        if (br) {                                        /* Gemma */
            sb_t args; sb_init(&args);
            if (gem_json(br, te, &args)) add_call(po, trim_dup(blk + 5, (size_t)(br - blk) - 5), args.data);
            else { sb_free(&args); sb_append_mem(&po->text, blk, (size_t)(te - blk)); }
        } else if (fn && fn < te) {
            const char *fne = (const char *)memchr(fn + 10, '>', (size_t)(te - (fn + 10)));
            if (fne) {
                char *fname = trim_dup(fn + 10, (size_t)(fne - (fn + 10)));
                const char *body = fne + 1;
                const char *fend = strstr(body, "</function>");
                if (!fend || fend > te) fend = te;
                sb_t args;
                sb_init(&args);
                sb_append_char(&args, '{');
                int first = 1;
                const char *pp = body;
                while (pp < fend) {
                    const char *ps = strstr(pp, "<parameter=");
                    if (!ps || ps >= fend) break;
                    const char *pse = (const char *)memchr(ps + 11, '>', (size_t)(fend - (ps + 11)));
                    if (!pse) break;
                    char *pname = trim_dup(ps + 11, (size_t)(pse - (ps + 11)));
                    const char *vs = pse + 1;
                    /* Strip a single leading newline after <parameter=...> */
                    if (vs < fend && *vs == '\r') vs++;
                    if (vs < fend && *vs == '\n') vs++;
                    const char *ve = strstr(vs, "</parameter>");
                    if (!ve || ve > fend) { free(pname); break; }
                    size_t vlen = (size_t)(ve - vs);
                    if (vlen > 0 && vs[vlen - 1] == '\n') vlen--;
                    if (vlen > 0 && vs[vlen - 1] == '\r') vlen--;
                    if (!first) sb_append_char(&args, ',');
                    first = 0;
                    sb_json_cstr(&args, pname);
                    sb_append_char(&args, ':');
                    if (is_valid_json_value(vs, vlen)) sb_append_mem(&args, vs, vlen);
                    else sb_json_str(&args, vs, vlen);
                    free(pname);
                    pp = ve + 12;
                }
                sb_append_char(&args, '}');
                add_call(po, fname, args.data);
            }
        } else {
            /* JSON fallback inside <tool_call>...</tool_call>: {"name":"...","arguments":{...}} */
            char *jb = trim_dup(blk, (size_t)(te - blk));
            jval_t *jv = j_parse(jb, strlen(jb));
            free(jb);
            if (jv && jv->type == J_OBJ) {
                const char *jname = j_str(jv, "name", NULL);
                const jval_t *jargs = j_get(jv, "arguments"); if (!jargs) jargs = j_get(jv, "args");
                if (jname && *jname) {
                    sb_t args; sb_init(&args);
                    if (jargs && jargs->type == J_STR) {
                        jval_t *parsed = j_parse(jargs->str, jargs->slen);
                        if (parsed && parsed->type == J_OBJ) sb_jval_dump(&args, parsed);
                        else sb_append(&args, "{}");
                        j_free(parsed);
                    } else if (jargs) sb_jval_dump(&args, jargs);
                    else sb_append(&args, "{}");
                    add_call(po, strdup(jname), args.data);
                }
            }
            j_free(jv);
        }
        p = te + 12;
    }
    /* Trim trailing whitespace from text when tool calls were emitted */
    if (po->n_tcs > 0) {
        while (po->text.len > 0) {
            char c = po->text.data[po->text.len - 1];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') po->text.data[--po->text.len] = '\0';
            else break;
        }
    }
}

void parse_full_output(const chat_fmt *f, const char *raw, size_t len, parsed_out_t *po) {
    memset(po, 0, sizeof(*po));
    sb_init(&po->thinking);
    sb_init(&po->text);
    const char *p = raw, *end = raw + len;
    int in = f->in_think;
    chat_json_state js = {0};
    sb_t t;
    sb_init(&t);
    sb_append(&t, "");
    /* Qwen4 and Dory think only at the start of a reply, Gemma and Inkling where they say so. */
    const int marks = f->kind == CHAT_GEMMA || f->kind == CHAT_INKLING;
    while (p < end) {
        const int aware = f->plain && !in;
        const char *tag = in ? "</think>" : marks ? "<think>" : NULL;
        const char *q = tag ? chat_mark(p, (size_t)(end - p), tag, aware, js, NULL) : NULL;
        const size_t before = (size_t)((q ? q : end) - p);
        if (in) sb_append_mem(&po->thinking, p, before);
        else {
            sb_append_mem(&t, p, before);
            if (aware) chat_json_advance(&js, p, before);
        }
        if (!q) break;
        p = q + strlen(tag);
        if (in) while (p < end && (*p == '\n' || *p == '\r')) p++;
        in = !in;
        js = (chat_json_state){0};       /* control markers are not JSON text */
    }
    if (f->plain) sb_append_mem(&po->text, t.data, t.len);
    else parse_tool_calls_from_text(t.data, t.len, po);
    sb_free(&t);
}
