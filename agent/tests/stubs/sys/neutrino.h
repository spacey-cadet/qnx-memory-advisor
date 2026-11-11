/* Stand-in for QNX <sys/neutrino.h>, ONLY for the Linux host test build. */
#ifndef STUB_NEUTRINO_H
#define STUB_NEUTRINO_H

#include <signal.h>

#define SYSMGR_COID 0
int MsgRegisterEvent(struct sigevent *event, int coid);

#endif
