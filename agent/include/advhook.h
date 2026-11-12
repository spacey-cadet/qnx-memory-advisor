/*
 * advhook.h - tiny single-header latency hook for frame-based AI pipelines.
 *
 * Add it to any periodic pipeline (camera frame loop, audio buffer loop,
 * sensor loop) to report where each frame's time goes. It prints one JSON
 * line per frame that the advisor's latency analysis understands:
 *
 *   {"type":"frame","ts":12.345,"pid":42,"name":"vision_sim","frame":370,
 *    "dropped":0,"late_ms":0.21,
 *    "stages":{"capture":1.5,"preprocess":4.0,"infer":14.1,"act":0.8},
 *    "total_ms":20.7,"cpu_ms":20.4,"deadline_ms":33.333}
 *
 * Usage:
 *   advhook_t h;
 *   advhook_init(&h, "vision_sim", 33.3, stdout);
 *   for (;;) {
 *       // wait for the scheduled start of the frame (sched_ns, monotonic ns)
 *       advhook_frame_begin(&h, frame, dropped_since_last, sched_ns);
 *       capture();    advhook_stage(&h, "capture");
 *       preprocess(); advhook_stage(&h, "preprocess");
 *       infer();      advhook_stage(&h, "infer");
 *       advhook_frame_end(&h);          // prints the line, returns total_ms
 *   }
 *
 * Fields:
 *   late_ms   how late the frame started compared with its scheduled time
 *             (timer wake-up / scheduling delay). Pass sched_ns = 0 if the
 *             app has no schedule; then late_ms is 0.
 *   total_ms  from the SCHEDULED start to the end of the last stage, so it
 *             includes late_ms. This is what is compared with deadline_ms.
 *   cpu_ms    CPU time actually used by the calling thread during the frame.
 *             Wall time minus cpu_ms is time the thread was not running
 *             (preempted or blocked): the signal for CPU contention.
 *             If the OS has no per-thread CPU clock, wall time is used and
 *             contention cannot be detected.
 *
 * Single thread only: call all functions from the pipeline thread.
 * Stage names should be short and plain ASCII; other characters become '_'.
 */
#ifndef ADVHOOK_H
#define ADVHOOK_H

#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define ADVHOOK_MAX_STAGES 16
#define ADVHOOK_NAME_LEN 24

typedef struct {
    char name[64];
    double deadline_ms;
    FILE *out;
    long long t_init_ns;
    long frame, dropped;
    long long sched_ns, start_ns, mark_ns, cpu_start_ns;
    int nstages;
    char stage_name[ADVHOOK_MAX_STAGES][ADVHOOK_NAME_LEN];
    double stage_ms[ADVHOOK_MAX_STAGES];
} advhook_t;

static inline long long advhook_now_ns(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static inline long long advhook_cpu_ns(void)
{
#ifdef CLOCK_THREAD_CPUTIME_ID
    struct timespec t;

    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) == 0)
        return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
#endif
    return advhook_now_ns();
}

static inline void advhook_copy_clean(char *dst, size_t n, const char *src)
{
    size_t i, len = strlen(src);

    if (len >= n)
        len = n - 1;
    for (i = 0; i < len; i++) {
        unsigned char c = (unsigned char)src[i];

        dst[i] = (c == '"' || c == '\\' || c < 0x20) ? '_' : (char)c;
    }
    dst[len] = '\0';
}

static inline void advhook_init(advhook_t *h, const char *name, double deadline_ms, FILE *out)
{
    const char *base = strrchr(name, '/');

    memset(h, 0, sizeof *h);
    advhook_copy_clean(h->name, sizeof h->name, base ? base + 1 : name);
    h->deadline_ms = deadline_ms;
    h->out = out ? out : stdout;
    h->t_init_ns = advhook_now_ns();
}

/* sched_ns: the frame's scheduled start (CLOCK_MONOTONIC ns), or 0 if none. */
static inline void advhook_frame_begin(advhook_t *h, long frame, long dropped, long long sched_ns)
{
    h->frame = frame;
    h->dropped = dropped;
    h->start_ns = advhook_now_ns();
    h->sched_ns = sched_ns > 0 ? sched_ns : h->start_ns;
    h->mark_ns = h->start_ns;
    h->cpu_start_ns = advhook_cpu_ns();
    h->nstages = 0;
}

/* Ends the stage that ran since the previous call (or since frame_begin). */
static inline void advhook_stage(advhook_t *h, const char *stage)
{
    long long now = advhook_now_ns();

    if (h->nstages < ADVHOOK_MAX_STAGES) {
        advhook_copy_clean(h->stage_name[h->nstages], ADVHOOK_NAME_LEN, stage);
        h->stage_ms[h->nstages] = (double)(now - h->mark_ns) / 1e6;
        h->nstages++;
    }
    h->mark_ns = now;
}

/* Prints the JSON line and returns total_ms (scheduled start to now). */
static inline double advhook_frame_end(advhook_t *h)
{
    long long end = advhook_now_ns();
    double total_ms = (double)(end - h->sched_ns) / 1e6;
    double late_ms = (double)(h->start_ns - h->sched_ns) / 1e6;
    double cpu_ms = (double)(advhook_cpu_ns() - h->cpu_start_ns) / 1e6;
    double ts = (double)(h->start_ns - h->t_init_ns) / 1e9;
    int i;

    fprintf(h->out,
            "{\"type\":\"frame\",\"ts\":%.3f,\"pid\":%d,\"name\":\"%s\",\"frame\":%ld,"
            "\"dropped\":%ld,\"late_ms\":%.3f,\"stages\":{",
            ts, (int)getpid(), h->name, h->frame, h->dropped, late_ms);
    for (i = 0; i < h->nstages; i++)
        fprintf(h->out, "%s\"%s\":%.3f", i ? "," : "", h->stage_name[i], h->stage_ms[i]);
    fprintf(h->out, "},\"total_ms\":%.3f,\"cpu_ms\":%.3f,\"deadline_ms\":%.3f}\n", total_ms,
            cpu_ms, h->deadline_ms);
    fflush(h->out);
    return total_ms;
}

#endif /* ADVHOOK_H */
