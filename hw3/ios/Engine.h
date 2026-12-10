#pragma once
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int32_t generated, image, prefix, suffix, reused;
    bool stopped, cancelled;
    int32_t width, height;
    double firstToken, lastToken;
    const char * rgbHash;
} Metrics;
typedef void (*Stream)(void * receiver, const char * bytes, int length);
int64_t lifetimePeak(void);
void cancelDraft(bool cancel);
bool loadGGUF(const char * decoder, const char * encoder, int budget, bool gpu);
bool transcribe(const char * path, const char * system, bool cache,
                Metrics * stats, void * receiver, Stream stream);
#ifdef __cplusplus
}
#endif
