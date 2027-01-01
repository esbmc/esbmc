#include <assert.h>
#include <pthread.h>
#include <sched.h>

int main(void)
{
  int policy = -1;
  struct sched_param param;
  param.sched_priority = -1;
  if (pthread_getschedparam(pthread_self(), &policy, &param) != 0)
  {
    assert(policy == -1);
    return 1;
  }
  assert(policy == SCHED_OTHER || policy == SCHED_FIFO || policy == SCHED_RR);
  assert(param.sched_priority >= sched_get_priority_min(policy));
  assert(pthread_setschedparam(pthread_self(), policy, &param) >= 0);
  return 0;
}
