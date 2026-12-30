/* The JSON rules of src/jrule.c: documents that must pass and that must not, and random text that is
 * only steered by the rules, which must always come out as JSON that fits. */
#define _GNU_SOURCE
#include "../src/json.c"
#include "../src/jrule.c"
static int bad_n;
/* 1 = whole document accepted, 0 = refused or not finished */
static int accepts(const char *schema, const char *doc) {
    char err[200]; jval_t *s = schema ? j_parse(schema, strlen(schema)) : NULL;
    if (schema && !s) { printf("FAIL invalid test schema: %s\n", schema); bad_n++; return -1; }
    jrule *r = jrule_new(s, err, sizeof err);
    if (!r) { printf("FAIL %s: %s\n", schema, err); bad_n++; return -1; }
    int ok = 1; for (const char *p = doc; *p && ok; p++) { ok = jrule_fits(r, p, 1); jrule_take(r, p, 1); }
    /* the same in one piece, as one long token */
    jrule *q = jrule_new(s, err, sizeof err); if (jrule_fits(q, doc, strlen(doc)) != ok) { printf("FAIL pieces differ: %s\n", doc); bad_n++; }
    ok = ok && jrule_complete(r); jrule_free(q); jrule_free(r); j_free(s); return ok;
}
static void yes(const char *s, const char *d) { if (accepts(s, d) != 1) { printf("FAIL refused: %s\n  by %s\n", d, s ? s : "(any object)"); bad_n++; } }
static void no(const char *s, const char *d) { if (accepts(s, d) != 0) { printf("FAIL accepted: %s\n  by %s\n", d, s ? s : "(any object)"); bad_n++; } }

#define PERSON "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"names\":{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"maxItems\":2},\"age\":{\"type\":\"integer\"},\"kind\":{\"enum\":[\"cat\",\"catfish\",\"dog\",7,75]}},\"required\":[\"name\",\"age\"],\"additionalProperties\":false}"
#define TREE "{\"$ref\":\"#/$defs/t\",\"$defs\":{\"t\":{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"number\"},\"kids\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/t\"}}},\"required\":[\"v\"],\"additionalProperties\":false}}}"
#define MIXED "{\"type\":\"object\",\"properties\":{\"a\\\"b\":{\"type\":[\"string\",\"null\"],\"maxLength\":3,\"minLength\":1},\"p\":{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"x\":{\"const\":\"one\"}},\"required\":[\"x\"],\"additionalProperties\":false},{\"type\":\"object\",\"properties\":{\"x\":{\"const\":\"two\"},\"y\":{\"type\":\"boolean\"}},\"required\":[\"x\",\"y\"],\"additionalProperties\":false}]}},\"additionalProperties\":{\"type\":\"integer\"}}"

static uint64_t rng = 1; static unsigned rnd(unsigned n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (unsigned)(rng >> 20) % n; }
static void wander(const char *schema) {
    fprintf(stderr, "WANDER start %s\\n", schema ? schema : "(any)");
    char err[200]; jval_t *s = schema ? j_parse(schema, strlen(schema)) : NULL;
    if (schema && !s) { printf("FAIL invalid wander schema: %s\n", schema); bad_n++; return; }
    static const char *const base[] = { "{", "}", "[", "]", "\"", ",", ":", " ", "\n", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "F", "-", ".", "e", "true", "false", "null", "name", "age", "kind", "cat", "fish", "dog", "\"v\":", "\"kids\":[", "7", "5", "\\", "u00e9", "n", "\xc3", "\xa9", "\xe2\x82", "\xac", "\"}", "x", "\"x\":\"one\"", "\"two\"", "\"y\":", "a\\\"b", "p", "\xed\xa0\x80", "\xff", "\t", "/", "a", "b", "c", "d", "f", "g", "h", "i", "k", "l", "m", "o", "r", "s", "t", "u", "v", "w", "y", "z" };
    enum { NB0 = sizeof base / sizeof *base, NC = 64, NB = NB0 + NC };
    const char *bits[NB]; char cont[NC][2];
    for (int i = 0; i < NB0; i++) bits[i] = base[i];
    for (int i = 0; i < NC; i++) { cont[i][0] = (char)(0x80 + i); cont[i][1] = 0; bits[NB0 + i] = cont[i]; }
    for (int t = 0; t < 20; t++) {
        jrule *r = jrule_new(s, err, sizeof err); sb_t o; sb_init(&o); sb_append(&o, "");
        while (!jrule_over(r)) {
            int c[NB], n = 0; for (int i = 0; i < (int)NB; i++) if (jrule_fits(r, bits[i], strlen(bits[i]))) c[n++] = i;
            if (jrule_complete(r) && !rnd(3)) break;
            /* long documents are led to their end */
            int k = n ? c[rnd((unsigned)n)] : -1; if (o.len > 300) for (int i = 0; i < n; i++) if (strchr("}]\"", *bits[c[i]]) && bits[c[i]][1] == 0 && rnd(2)) k = c[i];
            if (k < 0) { printf("FAIL stuck after: %s\n", o.data); fprintf(stderr, "STUCK schema=%s len=%zu mode=%d utf8=%d digits=%d cp=%x high=%d ways=%d\\n", schema ? schema : "(any)", o.len, r->canon.mode, r->canon.utf8, r->canon.digits, r->canon.cp, r->canon.high, r->now.n); fprintf(stderr, "TOP node=%d ph=%d sub=%d seen=%llu max=%d text=%s\\n", r->now.w[0].f[r->now.w[0].n-1].node, r->now.w[0].f[r->now.w[0].n-1].ph, r->now.w[0].f[r->now.w[0].n-1].sub, (unsigned long long)r->now.w[0].f[r->now.w[0].n-1].seen, r->v[r->now.w[0].f[r->now.w[0].n-1].node].max, o.data); bad_n++; break; }
            jrule_take(r, bits[k], strlen(bits[k])); sb_append(&o, bits[k]); if (o.len > 20000) break;
        }
        jval_t *v = j_parse(o.data, o.len); if (o.len <= 20000 && !v) { printf("FAIL not JSON: %.300s\n", o.data); bad_n++; }
        if (o.len <= 20000 && accepts(schema, o.data) != 1) { printf("FAIL own text refused: %.300s\n", o.data); bad_n++; }
        j_free(v); sb_free(&o); jrule_free(r);
    }
    j_free(s);
}
static void parse_case(const char *text, int want) {
    jval_t *v = j_parse(text, strlen(text));
    if (!!v != want) { printf("FAIL parse %s: got %s\n", text, v ? "value" : "NULL"); bad_n++; }
    j_free(v);
}

int main(void) {
    yes(NULL, "{}"); yes(NULL, " {\"a\": [1, -2.5e+3, {\"b\": null}], \"\\u00e9\\n\": \"\xc3\xa9\", \"\": true}"); no(NULL, "[]"); no(NULL, "{\"a\":1,}"); no(NULL, "{\"a\" 1}"); no(NULL, "{\"a\":01}"); no(NULL, "{\"a\":1.}"); no(NULL, "{\"a\":tru}");
    no(NULL, "{\"a\":\"\n\"}"); no(NULL, "{\"a\":\"\\x\"}"); no(NULL, "{\"a\":\"\xc3\"}"); no(NULL, "{\"a\":\"\\ud800\"}"); no(NULL, "{} x"); no(NULL, "{'a':1}"); no(NULL, "{\"a\":\"\xed\xa0\x80\"}"); yes(NULL, "{\"a\":\"\xf0\x9f\x98\x80\"}");
    yes(PERSON, "{\"name\":\"A\",\"age\":3}"); yes(PERSON, "{ \"age\" : 3 , \"names\" : [ \"x\" , \"y\" ] , \"name\" : \"A\" }"); no(PERSON, "{\"name\":\"A\"}"); no(PERSON, "{\"name\":\"A\",\"age\":3.5}"); no(PERSON, "{\"name\":\"A\",\"age\":3,\"other\":1}");
    no(PERSON, "{\"name\":\"A\",\"name\":\"B\",\"age\":3}"); no(PERSON, "{\"name\":\"A\",\"age\":3,\"names\":[\"a\",\"b\",\"c\"]}"); no(PERSON, "{\"nam\":\"A\",\"age\":3}"); yes(PERSON, "{\"name\":\"A\",\"age\":3,\"kind\":\"cat\"}"); yes(PERSON, "{\"name\":\"A\",\"age\":-0,\"kind\":\"catfish\"}");
    yes(PERSON, "{\"name\":\"A\",\"kind\":7,\"age\":3}"); yes(PERSON, "{\"name\":\"A\",\"kind\":75 ,\"age\":3}"); no(PERSON, "{\"name\":\"A\",\"kind\":5,\"age\":3}"); no(PERSON, "{\"name\":\"A\",\"kind\":\"cats\",\"age\":3}");
    yes(TREE, "{\"v\":1,\"kids\":[{\"v\":2.5,\"kids\":[]},{\"kids\":[{\"v\":0}],\"v\":3}]}"); no(TREE, "{\"v\":1,\"kids\":[{\"kids\":[]}]}");
    yes(MIXED, "{\"a\\\"b\":null,\"p\":{\"x\":\"one\"},\"z\":4}"); yes(MIXED, "{\"a\\\"b\":\"abc\",\"p\":{\"x\":\"two\",\"y\":true}}"); no(MIXED, "{\"p\":{\"x\":\"two\"}}"); no(MIXED, "{\"p\":{\"x\":\"one\",\"y\":true}}"); no(MIXED, "{\"a\\\"b\":\"abcd\"}"); no(MIXED, "{\"a\\\"b\":\"\"}"); no(MIXED, "{\"z\":\"4\"}"); yes(MIXED, "{\"a\\\\\":4,\"pp\":5}");
    yes("{\"type\":\"integer\"}", "42"); yes("{\"type\":\"array\",\"items\":{\"type\":\"boolean\"},\"minItems\":2}", "[true,false]"); no("{\"type\":\"array\",\"items\":{\"type\":\"boolean\"},\"minItems\":2}", "[true]"); yes("{}", "\"x\""); yes("{\"properties\":{\"q\":{}}}", "{\"q\":[null]}");
    yes("{\"type\":\"object\",\"properties\":{},\"required\":[\"a\"]}", "{\"a\":1}"); no("{\"type\":\"object\",\"properties\":{},\"required\":[\"a\"]}", "{}");
    wander(NULL); wander(PERSON); wander(TREE); wander(MIXED);
    wander(NULL); wander(PERSON); wander(TREE); wander(MIXED);
    static const char *const wrong[] = { "{\"type\":\"thing\"}", "{\"$ref\":\"#/no\"}", "{\"$ref\":\"#\"}", "{\"enum\":[]}", "{\"allOf\":[{},{}]}", "{\"properties\":{\"a\":3}}", "{\"type\":\"integer\",\"const\":\"x\"}", "{\"type\":\"string\",\"enum\":[\"a\"],\"minLength\":2}", "{\"minItems\":1,\"maxItems\":0}", "{\"type\":\"array\",\"items\":[{\"type\":\"integer\"}]}", "{\"oneOf\":[{\"type\":\"number\"},{\"type\":\"integer\"}]}" };
    for (size_t i = 0; i < sizeof wrong / sizeof *wrong; i++) { char e[200]; jval_t *s = j_parse(wrong[i], strlen(wrong[i])); jrule *r = jrule_new(s, e, sizeof e); if (r || !e[0]) { printf("FAIL no complaint about %s\n", wrong[i]); bad_n++; } jrule_free(r); j_free(s); }
    { const char *x = "{\"anyOf\":[{\"$ref\":\"#\"},{\"$ref\":\"#\"},{\"type\":\"integer\"}]}"; yes(x, "5"); }

    /* The DOM parser is bounded and strict even when its input is not a C string. */
    static const char *const bad_json[] = { "[01]", "[1.]", "[0x10]", "{} trailing", "[1e]", "[1e+]", "[\"\\ud800\"]", "[\"\\udc00\"]", "[\"\\ud800\\u0041\"]", "[\"\\u0000\"]" };
    /* The last case is a valid string value; object keys with NUL are rejected because the DOM's key API is a C string. */
    for (size_t i = 0; i + 1 < sizeof bad_json / sizeof *bad_json; i++) parse_case(bad_json[i], 0);
    parse_case("[\"\\u0000\"]", 1);
    parse_case("{\"a\\u0000b\":1}", 0);
    parse_case("[\"\\ud83d\\ude00\"]", 1);
    parse_case("[1e999]", 1);
    { const char raw[] = { '[', '1', ']' }; jval_t *v = j_parse(raw, sizeof raw); if (!v) { printf("FAIL bounded non-NUL input\n"); bad_n++; } j_free(v); }
    { jval_t *v = j_parse("1.2345678901234567", 18); sb_t out; sb_init(&out); sb_jval_dump(&out, v); if (!out.data || strcmp(out.data, "1.2345678901234567")) { printf("FAIL number precision: %s\n", out.data ? out.data : "NULL"); bad_n++; } sb_free(&out); j_free(v); }
    yes("{\"const\":1.2345678901234567}", "1.2345678901234567");
    no("{\"const\":1.2345678901234567}", "1.234567890123457");
    yes("{\"const\":1e999}", "1e999");
    no("{\"const\":1e999}", "inf");

    /* Unsupported combinations are rejected rather than silently dropping a constraint. */
    yes("{\"minItems\":1}", "[1]"); no("{\"minItems\":1}", "[]");
    yes("{\"type\":\"array\",\"items\":false}", "[]"); no("{\"type\":\"array\",\"items\":false}", "[1]");
    yes("{\"type\":\"array\",\"items\":true}", "[1]");
    yes("{\"anyOf\":[{\"const\":0},{\"const\":1},{\"const\":2},{\"const\":3},{\"const\":4},{\"const\":5},{\"const\":6},{\"const\":7},{\"const\":8},{\"const\":9},{\"const\":10},{\"const\":11},{\"const\":12}]}", "12");
    yes(NULL, "{\"a\":\"\\ud83d\\ude00\"}");
    yes("{\"type\":\"string\"}", "\"\\u00ff\"");
    yes("{\"type\":\"string\"}", "\"\\u1234\"");
    yes("{\"type\":\"string\"}", "\"\xc4\x80\"");
    yes("{\"type\":\"string\"}", "\"\\ud800\\udc00\"");
    yes("{\"type\":\"number\"}", "0"); yes("{\"type\":\"number\"}", "-0"); yes("{\"type\":\"number\"}", "0.0"); yes("{\"type\":\"number\"}", "0e0");
    no("{\"type\":\"number\"}", "00"); no("{\"type\":\"number\"}", "001"); no("{\"type\":\"number\"}", "-00"); no("{\"type\":\"number\"}", "00.1");
    no("{\"type\":\"integer\"}", "00"); no("{\"type\":\"integer\"}", "001"); no("{\"const\":0}", "00");

    /* Exact numeric sets must discard impossible prefixes, while retaining
     * equivalent decimal and exponent spellings. */
    yes("{\"const\":7}", "7.0"); yes("{\"const\":7}", "70e-1");
    yes("{\"const\":7}", "0.7e1"); yes("{\"const\":7}", "0.07e2");
    yes("{\"const\":75}", "7.5e1"); no("{\"const\":7}", "0.07e1");
    {
        char e[200]; const char *schema = "{\"const\":7}";
        jval_t *s = j_parse(schema, strlen(schema)); jrule *r = jrule_new(s, e, sizeof e);
        if (jrule_fits(r, "8", 1)) { printf("FAIL impossible numeric prefix accepted\n"); bad_n++; }
        jrule_take(r, "0.07e", 5);
        if (jrule_fits(r, "1", 1)) { printf("FAIL impossible exponent prefix accepted\n"); bad_n++; }
        if (!jrule_fits(r, "2", 1)) { printf("FAIL viable exponent prefix rejected\n"); bad_n++; }
        jrule_take(r, "2", 1);
        if (!jrule_complete(r)) { printf("FAIL equivalent numeric value refused\n"); bad_n++; }
        jrule_free(r); j_free(s);
    }

    /* Already-seen keys under additionalProperties:false must be rejected on their first distinguishing byte, not only at the closing quote. */
    {
        char e[200]; jval_t *s = j_parse(PERSON, strlen(PERSON)); jrule *r = jrule_new(s, e, sizeof e);
        const char *pre = "{\"age\":3,\"";
        for (const char *p = pre; *p; p++) jrule_take(r, p, 1);
        if (jrule_fits(r, "a", 1)) { printf("FAIL duplicate key prefix accepted\n"); bad_n++; }
        if (!jrule_fits(r, "n", 1)) { printf("FAIL unseen key prefix rejected\n"); bad_n++; }
        jrule_free(r); j_free(s);
    }

    /* Billion-laughs diamond DAG ($ref/anyOf) must finish in linear time, not O(2^40). */
    {
        sb_t s; sb_init(&s);
        sb_append(&s, "{\"$ref\":\"#/$defs/d0\",\"$defs\":{");
        for (int i = 0; i < 40; i++) {
            if (i) sb_append_char(&s, ',');
            sb_printf(&s, "\"d%d\":{\"anyOf\":[{\"$ref\":\"#/$defs/d%d\"},{\"$ref\":\"#/$defs/d%d\"}]}", i, i + 1, i + 1);
        }
        sb_append(&s, ",\"d40\":{\"type\":\"integer\"}}}");
        yes(s.data, "42");
        no(s.data, "\"not-int\"");
        sb_free(&s);
    }

    printf(bad_n ? "%d FAILED\n" : "jrule: ok\n", bad_n); return bad_n != 0;
}
