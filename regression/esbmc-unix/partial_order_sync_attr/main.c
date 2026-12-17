/* #10990: mutexes, condition variables and rwlocks initialised from
 * attribute objects keep their meaning; the model ignores the attributes. */
#define _GNU_SOURCE
#include <pthread.h>
#include <assert.h>
int x, done;
pthread_mutex_t m;
pthread_cond_t c;
pthread_rwlock_t rw;
void *t(void *arg)
{
  pthread_rwlock_wrlock(&rw);
  int v = x;
  x = v + 1;
  pthread_rwlock_unlock(&rw);
  pthread_mutex_lock(&m);
  int d = done;
  done = d + 1;
  pthread_cond_signal(&c);
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_mutexattr_t ma;
  pthread_condattr_t ca;
  pthread_rwlockattr_t ra;
  pthread_mutexattr_init(&ma);
  pthread_mutexattr_setpshared(&ma, PTHREAD_PROCESS_PRIVATE);
  pthread_mutexattr_setprotocol(&ma, PTHREAD_PRIO_NONE);
  pthread_mutex_init(&m, &ma);
  pthread_mutexattr_destroy(&ma);
  pthread_condattr_init(&ca);
  pthread_condattr_setpshared(&ca, PTHREAD_PROCESS_PRIVATE);
  pthread_cond_init(&c, &ca);
  pthread_condattr_destroy(&ca);
  pthread_rwlockattr_init(&ra);
  pthread_rwlockattr_setpshared(&ra, PTHREAD_PROCESS_PRIVATE);
  pthread_rwlock_init(&rw, &ra);
  pthread_rwlockattr_destroy(&ra);
  pthread_t id1, id2;
  pthread_create(&id1, 0, t, 0);
  pthread_create(&id2, 0, t, 0);
  pthread_join(id1, 0);
  pthread_join(id2, 0);
  assert(x == 2 && done == 2);
  return 0;
}
