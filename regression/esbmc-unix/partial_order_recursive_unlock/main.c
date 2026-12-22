/* #12708: a recursive mutex refuses an unlock by a thread that does not hold it
 * with EPERM (POSIX pthread_mutex_unlock), and its owner keeps it. */
#include <assert.h>
#include <errno.h>
#include <pthread.h>

pthread_mutex_t m;
int x;

void *owner(void *arg)
{
  pthread_mutex_lock(&m);
  x = 1;
  assert(x == 1);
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
  assert(rc == EPERM);
  pthread_mutex_lock(&m);
  x = 2;
  pthread_mutex_unlock(&m);
  pthread_join(t, 0);
  return 0;
}
