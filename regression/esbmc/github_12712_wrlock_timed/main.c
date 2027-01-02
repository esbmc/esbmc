// https://github.com/esbmc/esbmc/issues/12712
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <time.h>

int main(void)
{
  pthread_rwlock_t lock = PTHREAD_RWLOCK_INITIALIZER;
  struct timespec ts = {0, 0};
  if (pthread_rwlock_timedwrlock(&lock, &ts) == 0)
    assert(pthread_rwlock_tryrdlock(&lock) == EBUSY);
}
