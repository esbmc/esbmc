/* #12708: an unlock refused to another thread leaves the mutex held, so its
 * holder's own unlock passes the check that the caller holds the lock. */
#include <assert.h>
#include <errno.h>
#include <pthread.h>

pthread_mutex_t m;

void *intruder(void *arg)
{
  int rc = pthread_mutex_unlock(&m);
  assert(rc == EPERM);
  return 0;
}

int main(void)
{
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  pthread_t t;
  pthread_mutex_lock(&m);
  pthread_create(&t, 0, intruder, 0);
  pthread_join(t, 0);
  pthread_mutex_unlock(&m);
  return 0;
}
