/*
 * cpu_hog.c - fault injector: competes for CPU like a misbehaving process.
 *
 * Build for QNX (no extra library needed):
 *   qcc -Vgcc_ntox86_64 -Wall -O2 -o cpu_hog workloads/cpu_hog.c
 * On a Linux host for testing:  gcc -O2 -pthread -o cpu_hog workloads/cpu_hog.c
 *
 * Usage: cpu_hog [-t threads] [-d seconds] [-P prio]
 *   -t  number of busy threads (default 1). Use at least the CPU count to
 *       really compete with another process on every core.
 *   -d  stop after this many seconds (default: until Ctrl+C)
 *   -P  fixed priority (SCHED_FIFO) for the threads. A normal QNX shell runs
 *       at priority 10 (round-robin); to compete with it, use 10 or higher.
 *       Needs root. Careful: a FIFO hog at a high priority can starve the
 *       system, including your ssh session.
 */
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static volatile unsigned long g_sink;
static int g_prio = 0;
static double g_seconds = 0;

static void on_signal(int s)
{
    (void)s;
    g_stop = 1;
}

static double now_s(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

static void *burn(void *arg)
{
    double end = g_seconds > 0 ? now_s() + g_seconds : 0;
    unsigned long x = (unsigned long)(size_t)arg;

    if (g_prio > 0) {
        struct sched_param sp;

        memset(&sp, 0, sizeof sp);
        sp.sched_priority = g_prio;
        pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    }
    while (!g_stop && (end == 0 || now_s() < end)) {
        int i;

        for (i = 0; i < 100000; i++)
            x = x * 1664525UL + 1013904223UL;
        g_sink = x;
    }
    return NULL;
}

int main(int argc, char **argv)
{
    int threads = 1, opt, i;
    pthread_t tid[64];

    while ((opt = getopt(argc, argv, "t:d:P:")) != -1) {
        switch (opt) {
        case 't': threads = atoi(optarg); break;
        case 'd': g_seconds = atof(optarg); break;
        case 'P': g_prio = atoi(optarg); break;
        default:
            fputs("usage: cpu_hog [-t threads] [-d seconds] [-P prio]\n", stderr);
            return 2;
        }
    }
    if (threads < 1 || threads > 64) {
        fputs("cpu_hog: -t must be 1..64\n", stderr);
        return 2;
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    for (i = 0; i < threads; i++)
        pthread_create(&tid[i], NULL, burn, (void *)(size_t)(i + 1));
    fprintf(stderr, "cpu_hog: %d thread(s) running%s\n", threads,
            g_seconds > 0 ? "" : " (Ctrl+C or slay cpu_hog to stop)");
    for (i = 0; i < threads; i++)
        pthread_join(tid[i], NULL);
    return 0;
}
