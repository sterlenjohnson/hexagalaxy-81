#pragma once
/* JSON output that cannot be wrong: a reply is followed byte by byte against a JSON schema, and a
 * token that would break it is never chosen. Supported keywords: type (also a list), properties,
 * required, additionalProperties, items, minItems, maxItems, minLength, maxLength, enum, const,
 * anyOf, allOf with one part, $ref inside the document (plus standard metadata annotations such as
 * $defs, title, description, default, strict). Unsupported keywords (including oneOf, pattern, minimum,
 * format) are rejected with an error instead of being silently ignored. */
#include "json.h"
#include <stdint.h>
typedef struct jrule jrule;
/* schema NULL: any JSON object. Returns NULL and a reason in err when the schema cannot be used */
jrule *jrule_new(const jval_t *schema, char *err, size_t cap);
void   jrule_free(jrule *r);
int    jrule_fits(const jrule *r, const char *p, size_t n);     /* could these bytes come next? n >= 1 */
void   jrule_take(jrule *r, const char *p, size_t n);           /* they did */
int    jrule_complete(const jrule *r);                          /* the text so far is a whole document */
int    jrule_over(const jrule *r);                              /* ... and nothing more may follow */
