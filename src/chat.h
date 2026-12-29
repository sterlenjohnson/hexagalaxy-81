#pragma once
/* The messages of an API request written in the model's own prompt format, and replies
 * split into thinking, text and tool calls. */
#include "json.h"
#include "tok.h"
enum { CHAT_QWEN, CHAT_GEMMA, CHAT_DORY, CHAT_INKLING };
typedef struct {
    int kind; const tokenizer *tok;
    int empty_thought;            /* Gemma: replies without thinking start with an empty thought */
    const char *note;             /* added to the system prompt */
    int plain;                    /* the reply is JSON: no tool calls in it */
    size_t head;                  /* set by chat_prompt(): bytes before the first message after the system prompt */
    int in_think;                 /* set by chat_prompt(): the reply starts inside its thinking */
    int mode;                     /* used by chat_piece(); 0 before the first token of a reply */
} chat_fmt;

/* JSON string state used when looking for model control markers.  A marker in a
 * JSON string is ordinary text; a marker outside one is a model control. */
typedef struct { int string, escape; } chat_json_state;
void chat_json_advance(chat_json_state *s, const char *p, size_t n);
const char *chat_mark(const char *p, size_t n, const char *tag, int json_aware,
                      chat_json_state state, size_t *partial);
/* prompt text up to where the reply starts; free() it */
char *chat_prompt(chat_fmt *f, const jval_t *sys, const jval_t *msgs, const jval_t *tools, int think);
/* text of one turn of a chat on the command line (Gemma, Dory, Inkling): closes the last reply unless
 * this is the first turn, adds the message with its pictures and opens the next reply; free() it */
char *chat_turn(const chat_fmt *f, int first, const char *system, const char *pics, const char *msg, int think);
/* text of one token of a reply, returns its length. The marks of every model are written as
 * <think> </think> <tool_call> </tool_call> */
int chat_piece(chat_fmt *f, int id, char *out, int cap);

typedef struct { char *name, *args_json, id[32]; } parsed_tc_t;          /* args_json: a JSON object */
typedef struct { sb_t thinking, text; parsed_tc_t *tcs; size_t n_tcs; } parsed_out_t;
void parse_full_output(const chat_fmt *f, const char *raw, size_t len, parsed_out_t *po);
void parsed_out_free(parsed_out_t *po);
