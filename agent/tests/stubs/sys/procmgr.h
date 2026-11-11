/* Stand-in for QNX <sys/procmgr.h>, ONLY for building memagent on a Linux host
 * to test its logic. On QNX the real header from the SDP is used. */
#ifndef STUB_PROCMGR_H
#define STUB_PROCMGR_H

#include <signal.h>
#include <stdint.h>

#define PROCMGR_VALUE_FREE_MEM 1u
#define PROCMGR_VALUE_PRIVATE_MEM 2u
#define SIGEV_NONE_INIT(e) ((e)->sigev_notify = SIGEV_NONE)

int procmgr_value_notify_add(unsigned type, int sub_id, uint64_t value, const struct sigevent *event);
uint64_t procmgr_value_current(int event_id);
int procmgr_event_notify_delete(int event_id);

#endif
