/* Prompts of src/chat.c against the chat templates of the model files (rendered once by
 * tools/chat_cases.py), and replies in each model's notation split into their parts. */
#define _GNU_SOURCE
#include "../src/json.c"
#include "../src/chat.c"
#include "../src/tok.c"

/* no pictures or sound here */
char *media_picture(const char *n, const unsigned char *d, size_t l) { (void)n; (void)d; (void)l; return strdup("<|message_user|><|content_image|>\x01P0\x02<|end_message|>"); }
char *media_sound(const char *n, const unsigned char *d, size_t l) { (void)n; (void)d; (void)l; return NULL; }
size_t media_base64(const char *s, size_t n, unsigned char **out) { *out = (unsigned char *)strdup(s); return n; }

static int bad;
static void check(const char *what, const char *got, const char *want) {
    if (!strcmp(got, want)) return;
    size_t i = 0; while (got[i] == want[i]) i++;
    const size_t a = i > 60 ? i - 60 : 0;
    printf("FAIL %s at byte %zu\n  got:  ...%.160s\n  want: ...%.160s\n", what, i, got + a, want + a); bad++;
}
static void drop(char *s, const char *t) { for (char *p; (p = strstr(s, t));) memmove(p, p + strlen(t), strlen(p + strlen(t)) + 1); }

static void prompts(void) {
    FILE *f = fopen("tools/data/chat_cases.json", "rb"); if (!f) { printf("FAIL no cases\n"); bad++; return; }
    static char buf[1 << 20]; const size_t n = fread(buf, 1, sizeof buf, f); fclose(f);
    jval_t *all = j_parse(buf, n); if (!all || all->type != J_ARR || all->count < 60) { printf("FAIL cases do not parse\n"); bad++; return; }
    for (size_t i = 0; i < all->count; i++) {
        const jval_t *c = all->items[i]; const char *m = j_str(c, "model", ""); const int think = j_int(c, "think", 0), g12 = !strcmp(m, "gemma12"), ink = !strcmp(m, "inkling");
        chat_fmt cf = { .kind = !strncmp(m, "gemma", 5) ? CHAT_GEMMA : !strcmp(m, "dory") ? CHAT_DORY : ink ? CHAT_INKLING : CHAT_QWEN, .empty_thought = g12 };
        char *got = chat_prompt(&cf, NULL, j_get(c, "messages"), j_get(c, "tools"), think), *want = strdup(j_str(c, "want", "")), what[128];
        /* on purpose: old replies of the 12B keep their empty thought, and Inkling's reply is opened as text */
        if (g12 && !think) { drop(got, "<|channel>thought\n<channel|>"); drop(want, "<|channel>thought\n<channel|>"); }
        const char open[] = "<|message_model|><|content_text|>"; const size_t l = strlen(got), o = sizeof open - 1;
        if (ink && l > o && !strcmp(got + l - o, open)) got[l - o] = 0;
        snprintf(what, sizeof what, "%s %s%s", m, j_str(c, "talk", ""), think ? " thinking" : ""); check(what, got, want); free(got); free(want);
    }
    j_free(all);
}
/* a reply given as tokens */
static void reply(int kind, int in_think, const char *const *tok, const char *think, const char *text, const char *call, const char *args) {
    int n = 0; while (tok[n]) n++;
    static int32_t types[64]; tokenizer t = { .n_vocab = n, .tokens = (char **)tok, .types = types, .gemma = 1 };
    chat_fmt f = { .kind = kind, .tok = &t, .in_think = in_think }; sb_t s; sb_init(&s); sb_append(&s, "");
    for (int i = 0; i < n; i++) { char b[512]; sb_append_mem(&s, b, (size_t)chat_piece(&f, i, b, sizeof b)); }
    parsed_out_t p; parse_full_output(&f, s.data, s.len, &p);
    check("reply: thinking", p.thinking.data ? p.thinking.data : "", think); check("reply: text", p.text.data ? p.text.data : "", text);
    check("reply: call", p.n_tcs ? p.tcs[0].name : "", call); check("reply: arguments", p.n_tcs ? p.tcs[0].args_json : "", args);
    parsed_out_free(&p); sb_free(&s);
}
#define R(...) (const char *const[]){ __VA_ARGS__, NULL }
int main(void) {
    prompts();
    reply(CHAT_QWEN, 1, R("Hm", "</think>", "\n\n", "Yes", "."), "Hm", "Yes.", "", "");
    reply(CHAT_QWEN, 0, R("Say <think> out loud"), "", "Say <think> out loud", "", "");
    reply(CHAT_QWEN, 0, R("Ok\n<tool_call>\n<function=f>\n<parameter=n>\n3\n</parameter>\n<parameter=s>\na b\n</parameter>\n</function>\n</tool_call>"), "", "Ok", "f", "{\"n\":3,\"s\":\"a b\"}");
    reply(CHAT_GEMMA, 0, R("<|channel>", "thought", "\n", "Hm", "<channel|>", "Yes"), "Hm", "Yes", "", "");
    reply(CHAT_GEMMA, 0, R("<|channel>", "thought\n", "<channel|>", "Yes"), "", "Yes", "", "");
    reply(CHAT_GEMMA, 0, R("<|tool_call>", "call", ":f{a:", "<|\"|>", "x, \"y\" {", "<|\"|>", ",b:[1,2.5,true],c:{d:null}}", "<tool_call|>"), "", "", "f", "{\"a\":\"x, \\\"y\\\" {\",\"b\":[1,2.5,true],\"c\":{\"d\":null}}");
    reply(CHAT_GEMMA, 0, R("<|tool_call>", "call:now{}", "<tool_call|>"), "", "", "now", "{}");
    reply(CHAT_GEMMA, 0, R("<|tool_call>", "call:f{a:[1,", "<tool_call|>"), "", "call:f{a:[1,", "", "");
    reply(CHAT_INKLING, 0, R("<|message_model|>", "<|content_thinking|>", "Hm", "<|end_message|>", "<|message_model|>", "<|content_text|>", "Yes", "<|end_message|>"), "Hm", "Yes", "", "");
    reply(CHAT_INKLING, 0, R("<|message_model|>", "f", "<|content_invoke_tool_json|>", "{\"name\":\"f\",\"args\":{\"a\":1}}", "<|end_message|>"), "", "", "f", "{\"a\":1}");
    /* a picture is a message of its own for Inkling */
    const char *req = "[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"data\":\"QUJD\"}},{\"type\":\"text\",\"text\":\"What is it?\"}]}]"; jval_t *m = j_parse(req, strlen(req));
    chat_fmt f = { .kind = CHAT_INKLING }; char *p = chat_prompt(&f, NULL, m, NULL, 0);
    check("inkling picture", p, "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_image|>\x01P0\x02<|end_message|><|message_user|><|content_text|>What is it?<|end_message|><|message_model|><|content_text|>"); free(p); j_free(m);
    printf(bad ? "%d FAILED\n" : "chat: all prompts and replies match\n", bad); return bad != 0;
}
