#include <assert.h>
#include <pthread.h>
#include <semaphore.h>
#include <time.h>
#include <errno.h>
int main(void)
{
  pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
  pthread_rwlock_t l = PTHREAD_RWLOCK_INITIALIZER;
  struct timespec t = {0, 0};
  sem_t s;

  assert(pthread_mutex_timedlock(&m, &t) == 0);
  pthread_mutex_unlock(&m);
  assert(pthread_rwlock_timedrdlock(&l, &t) == 0);
  pthread_rwlock_unlock(&l);
  assert(pthread_rwlock_timedwrlock(&l, &t) == 0);
  pthread_rwlock_unlock(&l);
  sem_init(&s, 0, 1);
  assert(sem_timedwait(&s, &t) == 0);

  sem_t *none = SEM_FAILED;
  assert(none != &s);
  assert(PTHREAD_PRIO_NONE != PTHREAD_PRIO_INHERIT);
  assert(PTHREAD_PRIO_INHERIT != PTHREAD_PRIO_PROTECT);
  assert(PTHREAD_MUTEX_STALLED != PTHREAD_MUTEX_ROBUST);
}
