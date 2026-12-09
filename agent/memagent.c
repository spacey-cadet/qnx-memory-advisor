/*
 * memagent.c - memory sampler for plumbedge, the edge-AI runtime health advisor.
 * Runs on QNX 8.0 (tested target: x86_64 in QEMU).
 *
 * Every <interval> seconds it emits one JSON line per process:
 *
 *   {"ts":5.0,"pid":120,"name":"infer_engine","rss_kb":921600,
 *    "sys_total_kb":1047552,"sys_free_kb":870000}
 *
 * Output goes to stdout ("-") or over TCP to the host (HOST PORT).
 *
 * QNX interfaces used (QNX SDP 8.0 documentation):
 *   - procmgr_value_notify_add() + procmgr_value_current()   <sys/procmgr.h>
 *       PROCMGR_VALUE_FREE_MEM     system free memory
 *       PROCMGR_VALUE_PRIVATE_MEM  MAP_PRIVATE memory of one process (by pid)
 *   - /proc/vm/stats               page_count, pages_free   (text, fallback)
 *   - /proc/<pid>/vmstat           as_stats.anon_rsv        (text, fallback)
 *   - /proc/<pid>/exefile          process name
 *
 * NOTE: the field is called "rss_kb" to match the advisor's input format, but
 * on QNX it carries the process's PRIVATE memory, which is what QNX bills to
 * the process and what a leak grows.
 *
 * Build (on the Ubuntu host, after `source ~/qnx800/qnxsdp-env.sh`):
 *   qcc -Vgcc_ntox86_64 -Wall -O2 -o memagent memagent.c -lsocket
 * (-lsocket is required on QNX for socket(), connect() and inet_pton())
 *
 * Usage:
 *   memagent [-i seconds] [-n samples] -          JSON lines to stdout
 *   memagent [-i seconds] [-n samples] HOST PORT  JSON lines over TCP
 *
 * For tests, MEMAGENT_PROC_ROOT can point at a fake /proc tree.
 */

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/neutrino.h>
#include <sys/procmgr.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define BUF_SZ 65536
#define OUT_SZ 65536
#define MEMAGENT_VERSION "0.2"
static uint64_t g_min_kb = 0; /* -m: skip processes below this private size */

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int s)
{
    (void)s;
    g_stop = 1;
}

static const char *proc_root(void)
{
    const char *e = getenv("MEMAGENT_PROC_ROOT");
    return (e && *e) ? e : "/proc";
}

/* Read a small file with a single read(): /proc/vm/stats is a snapshot that
 * "does not support incremental or repeated reads". */
static ssize_t slurp(const char *path, char *buf, size_t cap)
{
    int fd = open(path, O_RDONLY);
    ssize_t n;

    if (fd < 0)
        return -1;
    n = read(fd, buf, cap - 1);
    close(fd);
    if (n < 0)
        return -1;
    buf[n] = '\0';
    return n;
}

/* Find "key=<number>" (or "key: <number>") at the start of a line.
 * The number may be hex (0x...) or decimal; anything after it is ignored. */
static int find_u64(const char *text, const char *key, uint64_t *out)
{
    size_t kl = strlen(key);
    const char *p = text;

    while (p && *p) {
        const char *line = p;

        while (*line == ' ' || *line == '\t')
            line++;
        if (strncmp(line, key, kl) == 0) {
            const char *q = line + kl;

            while (*q == ' ' || *q == '\t')
                q++;
            if (*q == '=' || *q == ':') {
                char *end;

                q++;
                while (*q == ' ' || *q == '\t')
                    q++;
                *out = strtoull(q, &end, 0);
                if (end != q)
                    return 1;
            }
        }
        p = strchr(p, '\n');
        if (p)
            p++;
    }
    return 0;
}

static uint64_t page_kb(void)
{
    long p = sysconf(_SC_PAGESIZE);

    if (p <= 0)
        p = 4096;
    return (uint64_t)p / 1024;
}

/* ---- system memory ---------------------------------------------------- */

static int g_free_ev = -1;
static struct sigevent g_free_sev;

static void init_free_mem(void)
{
    SIGEV_NONE_INIT(&g_free_sev);
    g_free_ev = procmgr_value_notify_add(PROCMGR_VALUE_FREE_MEM, 0, 0, &g_free_sev);
    if (g_free_ev < 0) {
        /* The docs say events must be registered with the system manager. */
        MsgRegisterEvent(&g_free_sev, SYSMGR_COID);
        g_free_ev = procmgr_value_notify_add(PROCMGR_VALUE_FREE_MEM, 0, 0, &g_free_sev);
    }
}

struct sysmem {
    uint64_t total_kb;   /* 0 if unknown */
    int64_t free_pm_kb;  /* from procmgr, -1 if unavailable */
    int64_t free_vm_kb;  /* from /proc/vm/stats, -1 if unavailable */
};

static void read_system(struct sysmem *s)
{
    static char buf[BUF_SZ];
    char path[512];
    uint64_t v;

    s->total_kb = 0;
    s->free_pm_kb = -1;
    s->free_vm_kb = -1;

    snprintf(path, sizeof path, "%s/vm/stats", proc_root());
    if (slurp(path, buf, sizeof buf) > 0) {
        if (find_u64(buf, "page_count", &v))
            s->total_kb = v * page_kb();
        if (find_u64(buf, "pages_free", &v))
            s->free_vm_kb = (int64_t)(v * page_kb());
    }
#ifdef _SC_PHYS_PAGES
    if (s->total_kb == 0) {
        long n = sysconf(_SC_PHYS_PAGES);

        if (n > 0)
            s->total_kb = (uint64_t)n * page_kb();
    }
#endif
    if (g_free_ev >= 0)
        s->free_pm_kb = (int64_t)(procmgr_value_current(g_free_ev) / 1024);
}

/* ---- per-process memory ----------------------------------------------- */

/* Private memory of one process in KB. Returns 1 on success. */
static int private_kb(int pid, uint64_t *kb)
{
    static char buf[BUF_SZ];
    struct sigevent sev;
    char path[512];
    uint64_t pages;
    int ev;

    SIGEV_NONE_INIT(&sev);
    ev = procmgr_value_notify_add(PROCMGR_VALUE_PRIVATE_MEM, pid, 0, &sev);
    if (ev >= 0) {
        uint64_t bytes = procmgr_value_current(ev);

        procmgr_event_notify_delete(ev);
        *kb = bytes / 1024;
        return 1;
    }
    /* Fallback: reserved anonymous pages from the vmstat file. */
    snprintf(path, sizeof path, "%s/%d/vmstat", proc_root(), pid);
    if (slurp(path, buf, sizeof buf) > 0 && find_u64(buf, "as_stats.anon_rsv", &pages)) {
        *kb = pages * page_kb();
        return 1;
    }
    return 0;
}

static void proc_name(int pid, char *out, size_t n)
{
    char path[512], buf[512];
    ssize_t r;
    size_t len, i;
    const char *base;

    out[0] = '\0';
    snprintf(path, sizeof path, "%s/%d/exefile", proc_root(), pid);
    r = slurp(path, buf, sizeof buf);
    if (r > 0) {
        while (r > 0 && (buf[r - 1] == '\n' || buf[r - 1] == '\r' || buf[r - 1] == ' '))
            buf[--r] = '\0';
        base = strrchr(buf, '/');
        base = base ? base + 1 : buf;
        len = strlen(base);
        if (len >= n)
            len = n - 1;
        for (i = 0; i < len; i++) {
            unsigned char c = (unsigned char)base[i];

            out[i] = (c == '"' || c == '\\' || c < 0x20) ? '_' : (char)c;
        }
        out[len] = '\0';
    }
    if (out[0] == '\0')
        snprintf(out, n, "pid%d", pid);
}

/* ---- output ----------------------------------------------------------- */

static int write_all(int fd, const char *p, size_t n)
{
    while (n > 0) {
        ssize_t w = write(fd, p, n);

        if (w < 0) {
            if (errno == EINTR)
                continue;
            return -1;
        }
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

/* Take one sample of every process. Returns 0, or -1 if the sink failed. */
static int sample_once(int fd, double ts)
{
    static char out[OUT_SZ];
    size_t len = 0;
    struct sysmem sm;
    int64_t free_kb;
    DIR *d;
    struct dirent *e;

    read_system(&sm);
    free_kb = sm.free_pm_kb >= 0 ? sm.free_pm_kb : sm.free_vm_kb;

    d = opendir(proc_root());
    if (!d)
        return 0;
    while ((e = readdir(d)) != NULL) {
        char *end;
        long pid;
        uint64_t kb;
        char name[128];
        int n;

        if (!isdigit((unsigned char)e->d_name[0]))
            continue;
        pid = strtol(e->d_name, &end, 10);
        if (*end != '\0' || pid <= 0)
            continue;
        if (pid == 1)
            continue; /* the kernel: its private memory always reads 0 */
        if (!private_kb((int)pid, &kb))
            continue; /* process exited, or no access */
        if (kb < g_min_kb)
            continue;
        proc_name((int)pid, name, sizeof name);

        if (len + 512 > sizeof out) {
            if (write_all(fd, out, len) < 0) {
                closedir(d);
                return -1;
            }
            len = 0;
        }
        n = snprintf(out + len, sizeof out - len,
                     "{\"ts\":%.1f,\"pid\":%ld,\"name\":\"%s\",\"rss_kb\":%llu", ts, pid, name,
                     (unsigned long long)kb);
        if (sm.total_kb > 0)
            n += snprintf(out + len + n, sizeof out - len - (size_t)n, ",\"sys_total_kb\":%llu",
                          (unsigned long long)sm.total_kb);
        if (free_kb >= 0)
            n += snprintf(out + len + n, sizeof out - len - (size_t)n, ",\"sys_free_kb\":%lld",
                          (long long)free_kb);
        n += snprintf(out + len + n, sizeof out - len - (size_t)n, "}\n");
        len += (size_t)n;
    }
    closedir(d);
    return (len > 0 && write_all(fd, out, len) < 0) ? -1 : 0;
}

static int connect_tcp(const char *host, int port)
{
    struct sockaddr_in a;
    int fd = socket(AF_INET, SOCK_STREAM, 0);

    if (fd < 0)
        return -1;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short)port);
    if (inet_pton(AF_INET, host, &a.sin_addr) != 1) {
        fprintf(stderr, "memagent: '%s' is not an IPv4 address\n", host);
        close(fd);
        return -1;
    }
    if (connect(fd, (struct sockaddr *)&a, sizeof a) < 0) {
        perror("memagent: connect");
        close(fd);
        return -1;
    }
    return fd;
}

static void usage(void)
{
    fputs("usage: memagent [-i seconds] [-n samples] -\n"
          "       memagent [-i seconds] [-n samples] HOST PORT\n"
          "  -i  sampling interval in seconds (default 5)\n"
          "  -n  stop after this many samples (default: run until Ctrl+C)\n"
          "  -m  only report processes using at least this many KB (default 0 = all)\n",
          stderr);
}

int main(int argc, char **argv)
{
    double interval = 5.0;
    long count = 0, taken = 0;
    int opt, fd, rest;
    struct timespec t0, now;
    struct sysmem sm;

    while ((opt = getopt(argc, argv, "i:n:m:h")) != -1) {
        switch (opt) {
        case 'i':
            interval = atof(optarg);
            break;
        case 'n':
            count = atol(optarg);
            break;
        case 'm':
            g_min_kb = strtoull(optarg, NULL, 10);
            break;
        default:
            usage();
            return 2;
        }
    }
    if (interval < 0.1) {
        fputs("memagent: interval must be at least 0.1 s\n", stderr);
        return 2;
    }
    rest = argc - optind;
    if (rest == 1 && strcmp(argv[optind], "-") == 0) {
        fd = 1;
    } else if (rest == 2) {
        fd = connect_tcp(argv[optind], atoi(argv[optind + 1]));
        if (fd < 0)
            return 1;
    } else {
        usage();
        return 2;
    }

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGPIPE, SIG_IGN);

    init_free_mem();
    read_system(&sm);
    fprintf(stderr,
            "memagent %s: page=%llu KB, total=%llu KB, free via procmgr=%lld KB, "
            "free via /proc/vm/stats=%lld KB "
            "(-1 = unavailable)\n",
            MEMAGENT_VERSION, (unsigned long long)page_kb(), (unsigned long long)sm.total_kb,
            (long long)sm.free_pm_kb, (long long)sm.free_vm_kb);

    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (!g_stop) {
        double ts, wait_s;
        struct timespec req;

        clock_gettime(CLOCK_MONOTONIC, &now);
        ts = (double)(now.tv_sec - t0.tv_sec) + (double)(now.tv_nsec - t0.tv_nsec) / 1e9;
        if (sample_once(fd, ts) < 0) {
            fputs("memagent: output closed, stopping\n", stderr);
            break;
        }
        if (count > 0 && ++taken >= count)
            break;

        clock_gettime(CLOCK_MONOTONIC, &now);
        wait_s = interval - (((double)(now.tv_sec - t0.tv_sec) +
                              (double)(now.tv_nsec - t0.tv_nsec) / 1e9) -
                             ts);
        if (wait_s > 0) {
            req.tv_sec = (time_t)wait_s;
            req.tv_nsec = (long)((wait_s - (double)req.tv_sec) * 1e9);
            nanosleep(&req, NULL); /* returns early on Ctrl+C */
        }
    }
    if (fd != 1)
        close(fd);
    return 0;
}
