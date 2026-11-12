/*
 * vision_sim.c - synthetic camera-pipeline workload (QNX 8.0 or any POSIX OS).
 *
 * Acts like an edge vision pipeline: every frame period it "captures" a frame
 * (touches a frame buffer), "preprocesses", "runs inference" and "acts". The
 * stages burn real CPU time, so contention, priority and memory behave like a
 * real pipeline. There is NO real model: the timing is real, the work is fake.
 *
 * It reports per-frame timings with advhook.h (JSON lines on stdout).
 *
 * Build on the host for QNX:
 *   qcc -Vgcc_ntox86_64 -Wall -O2 -I agent/include -o vision_sim workloads/vision_sim.c
 *
 * Usage: vision_sim [options]
 *   -f fps         frames per second (default 30); deadline = one frame period
 *   -t seconds     run time, 0 = until Ctrl+C (default 0)
 *   -c kb          frame buffer size in KB (default 2700, about 720p RGB)
 *   -p ms          CPU time of the preprocess stage (default 4.0)
 *   -i ms          CPU time of the inference stage (default 14.0)
 *   -a ms          CPU time of the act stage (default 0.8)
 *   -P prio        run at this fixed priority (SCHED_FIFO); needs root
 *   -o file        write JSON lines to a file instead of stdout
 *  Fault injection (simulated problems):
 *   -L kb          leak this many KB every frame (never freed)
 *   -D ms          make inference slower by this many ms per minute of run time
 */
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "advhook.h"

static volatile sig_atomic_t g_stop = 0;
static volatile unsigned long g_sink;

static void on_signal(int s)
{
    (void)s;
    g_stop = 1;
}

/* Burn `ms` milliseconds of THIS THREAD's CPU time. If the thread is
 * preempted, wall time grows but CPU time does not. */
static void spin_cpu_ms(double ms)
{
    long long start = advhook_cpu_ns();
    long long target = (long long)(ms * 1e6);
    unsigned long x = g_sink;

    while (advhook_cpu_ns() - start < target) {
        int i;

        for (i = 0; i < 2000; i++)
            x = x * 1664525UL + 1013904223UL;
    }
    g_sink = x;
}

static void add_ns(struct timespec *t, long long ns)
{
    t->tv_sec += (time_t)(ns / 1000000000LL);
    t->tv_nsec += (long)(ns % 1000000000LL);
    if (t->tv_nsec >= 1000000000L) {
        t->tv_sec++;
        t->tv_nsec -= 1000000000L;
    }
}

static long long ts_ns(const struct timespec *t)
{
    return (long long)t->tv_sec * 1000000000LL + t->tv_nsec;
}

int main(int argc, char **argv)
{
    double fps = 30, pre_ms = 4.0, inf_ms = 14.0, act_ms = 0.8, degrade = 0;
    long duration = 0, frame_kb = 2700, leak_kb = 0;
    int prio = 0, opt;
    const char *outpath = NULL;
    FILE *out = stdout;
    advhook_t h;
    struct timespec next;
    long long period_ns, t0;
    long frame = 0, pending = 0, dropped_total = 0;
    unsigned char *buf;

    while ((opt = getopt(argc, argv, "f:t:c:p:i:a:P:o:L:D:")) != -1) {
        switch (opt) {
        case 'f': fps = atof(optarg); break;
        case 't': duration = atol(optarg); break;
        case 'c': frame_kb = atol(optarg); break;
        case 'p': pre_ms = atof(optarg); break;
        case 'i': inf_ms = atof(optarg); break;
        case 'a': act_ms = atof(optarg); break;
        case 'P': prio = atoi(optarg); break;
        case 'o': outpath = optarg; break;
        case 'L': leak_kb = atol(optarg); break;
        case 'D': degrade = atof(optarg); break;
        default:
            fputs("usage: vision_sim [-f fps] [-t secs] [-c kb] [-p ms] [-i ms] [-a ms] "
                  "[-P prio] [-o file] [-L leak_kb] [-D ms_per_min]\n",
                  stderr);
            return 2;
        }
    }
    if (fps < 1 || fps > 1000 || frame_kb < 1) {
        fputs("vision_sim: invalid -f or -c\n", stderr);
        return 2;
    }
    if (outpath && strcmp(outpath, "-") != 0) {
        out = fopen(outpath, "w");
        if (!out) {
            perror("vision_sim: fopen");
            return 1;
        }
    }
    if (prio > 0) {
        struct sched_param sp;
        int e;

        memset(&sp, 0, sizeof sp);
        sp.sched_priority = prio;
        e = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
        if (e != 0)
            fprintf(stderr, "vision_sim: cannot set priority %d: %s\n", prio, strerror(e));
    }

    buf = malloc((size_t)frame_kb * 1024);
    if (!buf) {
        fputs("vision_sim: out of memory\n", stderr);
        return 1;
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    period_ns = (long long)(1e9 / fps);
    advhook_init(&h, argv[0], 1000.0 / fps, out);
    clock_gettime(CLOCK_MONOTONIC, &next);
    t0 = ts_ns(&next);

    while (!g_stop) {
        double elapsed_min, total_ms;
        long skipped;

        if (duration > 0 && ts_ns(&next) - t0 >= (long long)duration * 1000000000LL)
            break;
        while (!g_stop && clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL) == EINTR)
            ;
        if (g_stop)
            break;
        elapsed_min = (double)(ts_ns(&next) - t0) / 6e10;

        advhook_frame_begin(&h, frame, pending, ts_ns(&next));

        /* capture: write the frame buffer (memory bandwidth), maybe leak */
        memset(buf, (int)(frame & 0xff), (size_t)frame_kb * 1024);
        if (leak_kb > 0) {
            char *leak = malloc((size_t)leak_kb * 1024);

            if (leak)
                memset(leak, 1, (size_t)leak_kb * 1024);
        }
        advhook_stage(&h, "capture");

        spin_cpu_ms(pre_ms);
        advhook_stage(&h, "preprocess");

        spin_cpu_ms(inf_ms + degrade * elapsed_min);
        advhook_stage(&h, "infer");

        spin_cpu_ms(act_ms);
        advhook_stage(&h, "act");

        total_ms = advhook_frame_end(&h);

        /* Frame slots that already passed while we were busy are dropped. */
        skipped = (long)(total_ms / (1000.0 / fps));
        pending = skipped;
        dropped_total += skipped;
        frame++;
        add_ns(&next, (long long)(skipped + 1) * period_ns);
    }
    fprintf(stderr, "vision_sim: %ld frames processed, %ld dropped\n", frame, dropped_total);
    if (out != stdout)
        fclose(out);
    return 0;
}
