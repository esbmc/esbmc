#include <assert.h>
#include <sched.h>
int main(void)
{
  struct sched_param p;
  p.sched_priority = 5;
  // the priority of this process is not known
  if (sched_getparam(0, &p) == 0)
    assert(p.sched_priority == 5);
}
