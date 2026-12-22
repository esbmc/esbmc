// https://github.com/esbmc/esbmc/issues/12712
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <time.h>

int main(void)
{
  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  struct timespec ts = {0, 0};
  if (pthread_mutex_timedlock(&lock, &ts) == 0)
    assert(pthread_mutex_trylock(&lock) != EBUSY);
}
