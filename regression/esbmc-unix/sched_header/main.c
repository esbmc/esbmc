#include <assert.h>
#include <errno.h>
#include <sched.h>
int main(void)
{
  struct sched_param p;
  int low = sched_get_priority_min(SCHED_FIFO);
  int high = sched_get_priority_max(SCHED_FIFO);

  // POSIX asks for at least 32 priorities
  assert(low >= 0 && high - low >= 31);
  assert(sched_get_priority_min(SCHED_RR) <= sched_get_priority_max(SCHED_RR));
  assert(sched_get_priority_max(-7) == -1 && errno == EINVAL);

  if (sched_getparam(0, &p) == 0)
    assert(p.sched_priority <= high);
  p.sched_priority = high;
  int r = sched_setscheduler(0, SCHED_FIFO, &p);
  assert(p.sched_priority == high);
  assert(sched_yield() == 0);
}
