/* Fake procmgr for the Linux host test.
 *  - free memory starts at 800 MB and drops 1 MB every time it is read
 *  - private memory of pid N is N MB, except pid 999, whose lookup fails so
 *    that the /proc/<pid>/vmstat fallback is exercised
 */
#include <stdint.h>
#include <sys/procmgr.h>

#define FREE_EV 100

static uint64_t g_free_bytes = 800ull * 1024 * 1024;
static int g_next_ev = 200;
static int g_ev_pid[1000];

int MsgRegisterEvent(struct sigevent *event, int coid)
{
    (void)event;
    (void)coid;
    return 0;
}

int procmgr_value_notify_add(unsigned type, int sub_id, uint64_t value, const struct sigevent *event)
{
    (void)value;
    (void)event;
    if (type == PROCMGR_VALUE_FREE_MEM)
        return FREE_EV;
    if (type == PROCMGR_VALUE_PRIVATE_MEM) {
        int ev;

        if (sub_id == 999)
            return -1;
        ev = g_next_ev++;
        g_ev_pid[ev % 1000] = sub_id;
        return ev;
    }
    return -1;
}

uint64_t procmgr_value_current(int event_id)
{
    if (event_id == FREE_EV) {
        uint64_t v = g_free_bytes;

        g_free_bytes -= 1024ull * 1024;
        return v;
    }
    return (uint64_t)g_ev_pid[event_id % 1000] * 1024ull * 1024;
}

int procmgr_event_notify_delete(int event_id)
{
    (void)event_id;
    return 0;
}
