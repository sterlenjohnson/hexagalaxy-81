#pragma once
/* Hearing for models without an audio encoder: speech becomes text (Whisper), other sounds
 * become labels (Audio Spectrogram Transformer, AudioSet's 527 classes). */
#include <stddef.h>
typedef struct whisper whisper;
typedef struct sounds sounds;
/* 16 kHz mono samples from a file; free() the result */
float *aud_load(const char *path, size_t *n);
float *aud_load_mem(const unsigned char *data, size_t len, size_t *n);
whisper *whi_load(const char *path, int threads);
void whi_free(whisper *w);
/* transcript with [m:ss] marks when times is set; lang: "en", ... or NULL to detect. free() the result */
char *whi_run(whisper *w, const float *x, size_t n, const char *lang, int times);
sounds *snd_load(const char *path, int threads);
void snd_free(sounds *s);
/* "Dog 93%, Bark 80%": what is heard, per stretch of about ten seconds. free() the result */
char *snd_run(sounds *s, const float *x, size_t n);
