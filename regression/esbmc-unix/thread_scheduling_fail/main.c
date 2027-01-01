#include <assert.h>
#include <pthread.h>
#include <sched.h>

int main(void)
{
  int policy = SCHED_OTHER;
  struct sched_param param;
  pthread_getschedparam(pthread_self(), &policy, &param);
  assert(policy == SCHED_OTHER);
  return 0;
}
