#pragma once
/* Pictures and sound in prompts. A picture becomes a marker in the prompt text; the tokenizer
 * step below turns it into ids MEDIA_ID + k, and the models take media_row(k) as the embedding.
 * Sound becomes text: a transcript and labels of what is heard. The encoders are loaded for one
 * use and closed again. Encode before the model is loaded where possible: both together can
 * use up the phone's memory. */
#include <stddef.h>
#include "tok.h"
#define MEDIA_ID (1 << 24)          /* above every vocabulary */
enum { MEDIA_NONE, MEDIA_INKLING, MEDIA_QWEN, MEDIA_GEMMA };      /* how pictures are written into the prompt; Gemma 4 also hears sound itself */
typedef struct { const char *mmproj, *whisper, *sounds, *lang; int picture_tokens; } media_opts;
void media_init(const char *model_path, int kind, int threads, const media_opts *o);
/* prompt text for a picture / a sound file; NULL on failure, free() it. data NULL: read the file `name` */
char *media_picture(const char *name, const unsigned char *data, size_t len);
char *media_sound(const char *name, const unsigned char *data, size_t len);
/* only the transcript (server: /v1/audio/transcriptions) */
char *media_transcript(const char *name, const unsigned char *data, size_t len, const char *lang, int times);
int media_encode(tokenizer *t, const char *text, int *ids, int cap, int special);
int media_can_see(void);
/* 0 when the encoded pictures fit a model with this embedding size */
int media_check(int n_embd);
const float *media_row(int k);
/* place of row k in its picture/sound: index from its first row, and its size */
int media_place(int k, int *w, int *h);
int media_is_picture(int k);        /* distinguish a one-row picture from sound */
int media_largest(void);            /* rows of the largest picture */
size_t media_base64(const char *s, size_t n, unsigned char **out);
