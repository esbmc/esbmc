#include <assert.h>
#include <pthread.h>
#include <time.h>
int main(void)
{
  pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
  struct timespec t = {0, 0};
  pthread_mutex_lock(&m);
  // the lock is taken, so this may time out
  assert(pthread_mutex_timedlock(&m, &t) == 0);
}
