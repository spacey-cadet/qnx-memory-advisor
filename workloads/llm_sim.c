/*
 * llm_sim.c - synthetic LLM server workload (QNX 8.0 or any POSIX OS).
 *
 * Serves fake requests one after another: a prompt of N tokens is "prefilled"
 * (CPU work per prompt token), then tokens are "decoded" (CPU work per token),
 * and a KV cache that grows with the tokens is kept in real memory. There is
 * NO real model: the timing and the memory are real, the content is fake.
 *
 * Build for QNX:
 *   qcc -Vgcc_ntox86_64 -Wall -O2 -I agent/include -o llm_sim workloads/llm_sim.c
 *
 * Usage: llm_sim [options]
 *   -t seconds     run time (default 60)
 *   -g ms          pause between requests (default 500)
 *   -p tokens      average prompt length (default 200; varies +-50%)
 *   -n tokens      output tokens per request (default 48)
 *   -r ms          prefill CPU time per prompt token (default 2.0)
 *   -d ms          decode CPU time per output token (default 60)
 *   -K kb          KV cache per token (default 112 KB, about a 1B model)
 *   -R n           reset the KV cache every n requests (default 0 = never,
 *                  which is the bug this tool is meant to find)
 *   -D pct         decode gets this many percent slower per minute (fault)
 *   -o file        write JSON lines to a file instead of stdout
 */
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "llmhook.h"

static volatile sig_atomic_t g_stop = 0;
static volatile unsigned long g_sink;

static void on_signal(int s)
{
    (void)s;
    g_stop = 1;
}

static long long cpu_ns(void)
{
    struct timespec t;

#ifdef CLOCK_THREAD_CPUTIME_ID
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0)
        return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
#endif
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void spin_cpu_ms(double ms)
{
    long long start = cpu_ns(), target = (long long)(ms * 1e6);
    unsigned long x = g_sink;

    while (cpu_ns() - start < target) {
        int i;

        for (i = 0; i < 2000; i++)
            x = x * 1664525UL + 1013904223UL;
    }
    g_sink = x;
}

static void sleep_ms(long ms)
{
    struct timespec t = {ms / 1000, (ms % 1000) * 1000000L};

    while (nanosleep(&t, &t) == -1 && errno == EINTR && !g_stop)
        ;
}

int main(int argc, char **argv)
{
    long duration = 60, gap_ms = 500, prompt_avg = 200, out_tokens = 48, kv_kb = 112, reset_n = 0;
    double prefill_ms = 2.0, decode_ms = 60.0, degrade = 0;
    const char *outpath = NULL;
    FILE *out = stdout;
    llmhook_t h;
    long long t0;
    long req = 0, cache_tokens = 0, i;
    char *cache = NULL;
    size_t cache_cap = 0;
    int opt;

    while ((opt = getopt(argc, argv, "t:g:p:n:r:d:K:R:D:o:")) != -1) {
        switch (opt) {
        case 't': duration = atol(optarg); break;
        case 'g': gap_ms = atol(optarg); break;
        case 'p': prompt_avg = atol(optarg); break;
        case 'n': out_tokens = atol(optarg); break;
        case 'r': prefill_ms = atof(optarg); break;
        case 'd': decode_ms = atof(optarg); break;
        case 'K': kv_kb = atol(optarg); break;
        case 'R': reset_n = atol(optarg); break;
        case 'D': degrade = atof(optarg); break;
        case 'o': outpath = optarg; break;
        default:
            fputs("usage: llm_sim [-t secs] [-g ms] [-p tokens] [-n tokens] [-r ms] [-d ms] "
                  "[-K kb] [-R n] [-D pct_per_min] [-o file]\n",
                  stderr);
            return 2;
        }
    }
    if (prompt_avg < 2 || out_tokens < 2 || kv_kb < 1 || duration < 1) {
        fputs("llm_sim: invalid option value\n", stderr);
        return 2;
    }
    if (outpath && strcmp(outpath, "-") != 0) {
        out = fopen(outpath, "w");
        if (!out) {
            perror("llm_sim: fopen");
            return 1;
        }
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);
    srand(12345);
    llmhook_init(&h, argv[0], out);
    t0 = llmhook_now_ns();

    while (!g_stop && (llmhook_now_ns() - t0) < (long long)duration * 1000000000LL) {
        long prompt = prompt_avg / 2 + rand() % (prompt_avg + 1);
        double minutes = (double)(llmhook_now_ns() - t0) / 6e10;
        double slow = 1.0 + degrade / 100.0 * minutes;
        size_t need;

        if (reset_n > 0 && req > 0 && req % reset_n == 0) {
            free(cache);
            cache = NULL;
            cache_cap = 0;
            cache_tokens = 0;
        }
        llmhook_begin(&h, req, prompt);
        spin_cpu_ms(prefill_ms * (double)prompt);
        /* the prompt and the generated tokens land in the KV cache */
        cache_tokens += prompt + out_tokens;
        need = (size_t)cache_tokens * (size_t)kv_kb * 1024;
        if (need > cache_cap) {
            char *n = realloc(cache, need);

            if (!n) {
                fputs("llm_sim: out of memory\n", stderr);
                break;
            }
            memset(n + cache_cap, 1, need - cache_cap);  /* touch the new pages */
            cache = n;
            cache_cap = need;
        }
        llmhook_first_token(&h);
        for (i = 1; i < out_tokens && !g_stop; i++)
            spin_cpu_ms(decode_ms * slow);
        llmhook_end(&h, out_tokens, (long)(cache_cap / 1024));
        req++;
        sleep_ms(gap_ms);
    }
    fprintf(stderr, "llm_sim: %ld requests served\n", req);
    free(cache);
    if (out != stdout)
        fclose(out);
    return 0;
}
