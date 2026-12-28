/* Chat: the messages of an API request written in the model's own prompt format, and a
 * reply split into thinking, text and tool calls. */
#define _GNU_SOURCE
#include "chat.h"
#include "media.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* one picture or sound of a message, base64 (or a data: URL). Addresses are not fetched. */
static void sb_append_media(sb_t *s, const char *b64, int sound) {
    const char *c = b64 && !strncmp(b64, "data:", 5) ? strchr(b64, ',') : NULL; char *t = NULL; unsigned char *d = NULL;
    if (c) b64 = c + 1;
    if (b64 && *b64 && (c || !strstr(b64, "://"))) { size_t n = media_base64(b64, strlen(b64), &d); if (n) t = sound ? media_sound("recording", d, n) : media_picture("picture", d, n); }
    sb_append(s, t ? t : sound ? "[a sound recording that could not be read]\n" : "[a picture that could not be read]\n"); free(t); free(d);
}
static void sb_append_content_val(sb_t *s, const jval_t *c) {
    if (!c) return;
    if (c->type == J_STR) {
        sb_append_mem(s, c->str, c->slen);
    } else if (c->type == J_ARR) {
        for (size_t i = 0; i < c->count; i++) {
            const jval_t *it = c->items[i];
            if (!it) continue;
            if (it->type == J_STR) sb_append_mem(s, it->str, it->slen);
            else if (it->type == J_OBJ) {
                const char *tp = j_str(it, "type", "");
                if (strcmp(tp, "text") == 0) {
                    const char *tx = j_str(it, "text", "");
                    sb_append(s, tx);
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

/* ---------- Qwen4 ---------- */
static void sb_append_tool_call_xml(sb_t *s, const char *name, const jval_t *args) {
    sb_append(s, "<tool_call>\n<function=");
    sb_append(s, name ? name : "");
    sb_append(s, ">\n");
    jval_t *parsed = NULL;
    const jval_t *map = args;
    if (args && args->type == J_STR) {
        parsed = j_parse(args->str, args->slen);
        if (parsed && parsed->type == J_OBJ) map = parsed;
    }
    if (map && map->type == J_OBJ) {
        for (size_t i = 0; i < map->count; i++) {
            sb_append(s, "<parameter=");
            sb_append(s, map->keys[i]);
            sb_append(s, ">\n");
            const jval_t *val = map->items[i];
            if (val && val->type == J_STR) sb_append_mem(s, val->str, val->slen);
            else sb_jval_dump(s, val);
            sb_append(s, "\n</parameter>\n");
        }
    }
    if (parsed) j_free(parsed);
    sb_append(s, "</function>\n</tool_call>");
}

/* Format tools JSON array (OpenAI, Anthropic, or Ollama) into Qwen4 <tools> block */
static void sb_append_tools_header(sb_t *s, const jval_t *tools) {
    if (!tools || tools->type != J_ARR || tools->count == 0) return;
    sb_append(s,
        "\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n");
    for (size_t i = 0; i < tools->count; i++) {
        const jval_t *t = tools->items[i];
        if (!t || t->type != J_OBJ) continue;
        if (j_get(t, "function")) {
            sb_jval_dump(s, t);
        } else if (j_get(t, "input_schema")) {
            /* Convert Anthropic tool schema to OpenAI function wrapper */
            sb_append(s, "{\"type\":\"function\",\"function\":{\"name\":");
            sb_json_cstr(s, j_str(t, "name", ""));
            const char *desc = j_str(t, "description", NULL);
            if (desc) { sb_append(s, ",\"description\":"); sb_json_cstr(s, desc); }
            sb_append(s, ",\"parameters\":");
            sb_jval_dump(s, j_get(t, "input_schema"));
            sb_append(s, "}}");
        } else {
            sb_append(s, "{\"type\":\"function\",\"function\":");
            sb_jval_dump(s, t);
            sb_append(s, "}");
        }
        sb_append_char(s, '\n');
    }
    sb_append(s,
        "</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n"
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>");
}

static void qwen_prompt(sb_t *s, const msgs_t *l, const jval_t *tools, int think) {
    sb_printf(s, "<|im_start|>system\nReasoning effort is set to %s.", think ? "high" : "off");
    sb_append_tools_header(s, tools);
    sb_append(s, "<|im_end|>\n");
    for (int i = 0; i < l->n; i++) {
        const msg_t *m = &l->m[i];
        static const char *const role[] = { "system", "user", "assistant", "tool" };
        sb_printf(s, "<|im_start|>%s\n", role[m->role]);
        if (m->role == BOT) { sb_append(s, "<think>"); sb_append(s, m->think.data); sb_append(s, "</think>"); }
        sb_append(s, m->text.data);
        for (int k = 0; k < m->n_calls; k++) sb_append_tool_call_xml(s, m->calls[k].name, m->calls[k].args);
        sb_append(s, m->role == TOOL ? "\n<|im_end|>\n" : "<|im_end|>\n");
    }
    sb_append(s, think ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
}

char *chat_prompt(const chat_fmt *f, const jval_t *sys, const jval_t *msgs, const jval_t *tools, int think) {
    msgs_t l = msgs_read(sys, msgs); sb_t s; sb_init(&s);
    (void)f;
    qwen_prompt(&s, &l, tools, think);
    msgs_free(&l);
    return s.data;
}

int chat_piece(chat_fmt *f, int id, char *out, int cap) { return tok_decode((tokenizer *)f->tok, id, out, cap); }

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
    char c = s[0];
    if (c == '{' || c == '[' || c == '"') {
        jval_t *v = j_parse(s, n);
        if (!v) return 0;
        j_free(v);
        return 1;
    }
    if ((n == 4 && memcmp(s, "true", 4) == 0) ||
        (n == 5 && memcmp(s, "false", 5) == 0) ||
        (n == 4 && memcmp(s, "null", 4) == 0)) return 1;
    if (c == '-' || (c >= '0' && c <= '9')) {
        char *ep = NULL;
        (void)strtod(s, &ep);
        if (ep == s + n) return 1;
    }
    return 0;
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
        const char *fn = strstr(blk, "<function=");
        if (fn && fn < te) {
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
                po->tcs = (parsed_tc_t *)realloc(po->tcs, (po->n_tcs + 1) * sizeof(*po->tcs));
                if (!po->tcs) abort();
                parsed_tc_t *dst = &po->tcs[po->n_tcs++];
                dst->name = fname;
                dst->args_json = args.data;
                snprintf(dst->id, sizeof(dst->id), "call_%llu_%zu",
                         (unsigned long long)call_seq, po->n_tcs);
            }
        } else {
            /* JSON fallback inside <tool_call>...</tool_call>: {"name":"...","arguments":{...}} */
            char *jb = trim_dup(blk, (size_t)(te - blk));
            jval_t *jv = j_parse(jb, strlen(jb));
            free(jb);
            if (jv && jv->type == J_OBJ) {
                const char *jname = j_str(jv, "name", NULL);
                const jval_t *jargs = j_get(jv, "arguments");
                if (jname && *jname) {
                    sb_t args; sb_init(&args);
                    if (jargs && jargs->type == J_STR) sb_append_mem(&args, jargs->str, jargs->slen);
                    else if (jargs) sb_jval_dump(&args, jargs);
                    else sb_append(&args, "{}");
                    po->tcs = (parsed_tc_t *)realloc(po->tcs, (po->n_tcs + 1) * sizeof(*po->tcs));
                    if (!po->tcs) abort();
                    parsed_tc_t *dst = &po->tcs[po->n_tcs++];
                    dst->name = strdup(jname);
                    dst->args_json = args.data;
                    snprintf(dst->id, sizeof(dst->id), "call_%llu_%zu",
                             (unsigned long long)call_seq, po->n_tcs);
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

void parse_full_output(const char *raw, size_t len, int started_in_think, parsed_out_t *po) {
    memset(po, 0, sizeof(*po));
    sb_init(&po->thinking);
    sb_init(&po->text);
    const char *body = raw;
    size_t blen = len;
    if (started_in_think) {
        const char *te = strstr(raw, "</think>");
        if (te) {
            sb_append_mem(&po->thinking, raw, (size_t)(te - raw));
            body = te + 8;
            while (body < raw + len && (*body == '\n' || *body == '\r')) body++;
            blen = (size_t)((raw + len) - body);
        } else {
            sb_append_mem(&po->thinking, raw, len);
            return;
        }
    }
    parse_tool_calls_from_text(body, blen, po);
}
