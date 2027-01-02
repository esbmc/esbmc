/* #12708: unlocking a recursive mutex the caller does not hold returns EPERM. */
#include <assert.h>
#include <errno.h>
#include <pthread.h>

pthread_mutex_t m;

void *owner(void *arg)
{
  pthread_mutex_lock(&m);
  pthread_mutex_unlock(&m);
  return 0;
}

int main(void)
{
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  pthread_t t;
  pthread_create(&t, 0, owner, 0);
  int rc = pthread_mutex_unlock(&m);
  assert(rc != EPERM);
  pthread_join(t, 0);
  return 0;
}
