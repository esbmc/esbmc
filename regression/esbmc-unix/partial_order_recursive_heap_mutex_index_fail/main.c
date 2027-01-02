/* #10990: a recursive mutex in a heap array, locked again at another index
 * expression that names it, is free once both unlocks have run, so the
 * update of x after them is lost. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
pthread_mutex_t *ms;
long d;
int x;
void *t(void *arg)
{
  long i = (long)arg;
  pthread_mutex_lock(&ms[i]);
  pthread_mutex_lock(&ms[i + d]);
  pthread_mutex_unlock(&ms[i + d]);
  pthread_mutex_unlock(&ms[i]);
  int v = x;
  x = v + 1;
  return 0;
}
int main()
{
  ms = malloc(2 * sizeof(pthread_mutex_t));
  if (!ms)
    return 0;
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&ms[0], &attr);
  pthread_mutex_init(&ms[1], &attr);
  pthread_t a, b;
  pthread_create(&a, 0, t, (void *)0);
  pthread_create(&b, 0, t, (void *)0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
