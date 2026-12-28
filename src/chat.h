#pragma once
/* The messages of an API request written in the model's own prompt format, and replies
 * split into thinking, text and tool calls. */
#include "json.h"
#include "tok.h"
enum { CHAT_QWEN };
typedef struct { int kind; const tokenizer *tok; } chat_fmt;
/* prompt text up to where the reply starts; free() it */
char *chat_prompt(const chat_fmt *f, const jval_t *sys, const jval_t *msgs, const jval_t *tools, int think);
/* text of one token of a reply; returns its length */
int chat_piece(chat_fmt *f, int id, char *out, int cap);

typedef struct { char *name, *args_json, id[32]; } parsed_tc_t;          /* args_json: a JSON object */
typedef struct { sb_t thinking, text; parsed_tc_t *tcs; size_t n_tcs; } parsed_out_t;
void parse_full_output(const char *raw, size_t len, int started_in_think, parsed_out_t *po);
void parsed_out_free(parsed_out_t *po);
