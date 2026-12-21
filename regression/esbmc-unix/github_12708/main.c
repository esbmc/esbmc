/* A recursive mutex reports EPERM for an unlock by a thread that does not own
 * it (POSIX pthread_mutex_unlock), and its holder keeps it. */
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <semaphore.h>

pthread_mutex_t m;
sem_t locked, done;

void *owner(void *arg)
{
  assert(pthread_mutex_lock(&m) == 0);
  assert(pthread_mutex_lock(&m) == 0);
  assert(pthread_mutex_unlock(&m) == 0);
  sem_post(&locked);
  sem_wait(&done);
  assert(pthread_mutex_unlock(&m) == 0);
  assert(pthread_mutex_unlock(&m) == EPERM);
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  sem_init(&locked, 0, 0);
  sem_init(&done, 0, 0);
  pthread_create(&t, 0, owner, 0);
  sem_wait(&locked);
  assert(pthread_mutex_unlock(&m) == EPERM);
  assert(pthread_mutex_trylock(&m) == EBUSY);
  sem_post(&done);
  pthread_join(t, 0);
  return 0;
}
