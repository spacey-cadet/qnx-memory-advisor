/*
 * llmhook.h - tiny single-header hook for LLM-style request/response workloads.
 *
 * Prints one JSON line per request:
 *
 *   {"type":"request","ts":41.2,"pid":42,"name":"llm_sim","req":7,
 *    "prompt_tokens":312,"output_tokens":64,"ttft_ms":905.2,"decode_ms":6120.4,
 *    "total_ms":7025.6,"tps":10.3,"kv_kb":38400}
 *
 * Usage:
 *   llmhook_t h;
 *   llmhook_init(&h, "my_llm", stdout);
 *   llmhook_begin(&h, req_id, prompt_tokens);   // request accepted
 *   ... run the prompt (prefill) ...
 *   llmhook_first_token(&h);                    // first token produced
 *   ... generate the remaining tokens ...
 *   llmhook_end(&h, output_tokens, kv_cache_kb); // pass 0 if unknown
 *
 * ttft_ms    time from begin to the first token (prefill + queueing)
 * decode_ms  time from the first token to the end
 * tps        decode speed: (output_tokens - 1) / decode_ms, in tokens/second
 * kv_kb      size of the KV cache after the request (0 = not reported)
 *
 * Single thread only (call from the thread that drives the request).
 */
#ifndef LLMHOOK_H
#define LLMHOOK_H

#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char name[64];
    FILE *out;
    long long t_init_ns, begin_ns, first_ns;
    long req, prompt_tokens;
    int got_first;
} llmhook_t;

static inline long long llmhook_now_ns(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static inline void llmhook_init(llmhook_t *h, const char *name, FILE *out)
{
    const char *base = strrchr(name, '/');
    size_t i, n;

    memset(h, 0, sizeof *h);
    base = base ? base + 1 : name;
    n = strlen(base);
    if (n >= sizeof h->name)
        n = sizeof h->name - 1;
    for (i = 0; i < n; i++) {
        unsigned char c = (unsigned char)base[i];

        h->name[i] = (c == '"' || c == '\\' || c < 0x20) ? '_' : (char)c;
    }
    h->out = out ? out : stdout;
    h->t_init_ns = llmhook_now_ns();
}

static inline void llmhook_begin(llmhook_t *h, long req, long prompt_tokens)
{
    h->req = req;
    h->prompt_tokens = prompt_tokens;
    h->begin_ns = llmhook_now_ns();
    h->got_first = 0;
}

static inline void llmhook_first_token(llmhook_t *h)
{
    h->first_ns = llmhook_now_ns();
    h->got_first = 1;
}

static inline void llmhook_end(llmhook_t *h, long output_tokens, long kv_kb)
{
    long long end = llmhook_now_ns();
    double ttft, decode, total, tps = 0.0;

    if (!h->got_first)
        h->first_ns = end;
    ttft = (double)(h->first_ns - h->begin_ns) / 1e6;
    decode = (double)(end - h->first_ns) / 1e6;
    total = (double)(end - h->begin_ns) / 1e6;
    if (output_tokens > 1 && decode > 0)
        tps = (double)(output_tokens - 1) / (decode / 1000.0);
    fprintf(h->out,
            "{\"type\":\"request\",\"ts\":%.3f,\"pid\":%d,\"name\":\"%s\",\"req\":%ld,"
            "\"prompt_tokens\":%ld,\"output_tokens\":%ld,\"ttft_ms\":%.3f,\"decode_ms\":%.3f,"
            "\"total_ms\":%.3f,\"tps\":%.3f,\"kv_kb\":%ld}\n",
            (double)(h->begin_ns - h->t_init_ns) / 1e9, (int)getpid(), h->name, h->req,
            h->prompt_tokens, output_tokens, ttft, decode, total, tps, kv_kb);
    fflush(h->out);
}

#endif /* LLMHOOK_H */
