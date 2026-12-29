#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <time.h>
int main(void)
{
  pthread_condattr_t c;
  pthread_rwlockattr_t l;
  int i;

  pthread_condattr_init(&c);
  pthread_condattr_getclock(&c, &i);
  assert(i == CLOCK_REALTIME);
  pthread_condattr_setpshared(&c, PTHREAD_PROCESS_SHARED);
  assert(pthread_condattr_setclock(&c, CLOCK_MONOTONIC) == 0);
  assert(pthread_condattr_setclock(&c, CLOCK_PROCESS_CPUTIME_ID) == EINVAL);
  pthread_condattr_getclock(&c, &i);
  assert(i == CLOCK_MONOTONIC);
  pthread_condattr_getpshared(&c, &i);
  assert(i == PTHREAD_PROCESS_SHARED);

  // 1 is PTHREAD_RWLOCK_PREFER_WRITER_NP
  pthread_rwlockattr_init(&l);
  assert(pthread_rwlockattr_setkind_np(&l, 1) == 0);
  assert(pthread_rwlockattr_setkind_np(&l, 9) == EINVAL);
  pthread_rwlockattr_setpshared(&l, PTHREAD_PROCESS_SHARED);
  pthread_rwlockattr_getkind_np(&l, &i);
  assert(i == 1);
}
