#include <assert.h>
#include <pthread.h>
#include <errno.h>
int main(void)
{
  pthread_condattr_t c;
  pthread_rwlockattr_t l;
  pthread_barrierattr_t b;
  int i;

  assert(pthread_condattr_init(&c) == 0);
  pthread_condattr_getpshared(&c, &i);
  assert(i == PTHREAD_PROCESS_PRIVATE);
  assert(pthread_condattr_setpshared(&c, PTHREAD_PROCESS_SHARED) == 0);
  assert(pthread_condattr_setpshared(&c, 7) == EINVAL);
  pthread_condattr_getpshared(&c, &i);
  assert(i == PTHREAD_PROCESS_SHARED);
  assert(pthread_condattr_destroy(&c) == 0);

  assert(pthread_rwlockattr_init(&l) == 0);
  pthread_rwlockattr_getpshared(&l, &i);
  assert(i == PTHREAD_PROCESS_PRIVATE);
  assert(pthread_rwlockattr_setpshared(&l, PTHREAD_PROCESS_SHARED) == 0);
  assert(pthread_rwlockattr_setpshared(&l, 7) == EINVAL);
  pthread_rwlockattr_getpshared(&l, &i);
  assert(i == PTHREAD_PROCESS_SHARED);
  assert(pthread_rwlockattr_destroy(&l) == 0);

  assert(pthread_barrierattr_init(&b) == 0);
  pthread_barrierattr_getpshared(&b, &i);
  assert(i == PTHREAD_PROCESS_PRIVATE);
  assert(pthread_barrierattr_setpshared(&b, PTHREAD_PROCESS_SHARED) == 0);
  assert(pthread_barrierattr_setpshared(&b, 7) == EINVAL);
  pthread_barrierattr_getpshared(&b, &i);
  assert(i == PTHREAD_PROCESS_SHARED);
}
