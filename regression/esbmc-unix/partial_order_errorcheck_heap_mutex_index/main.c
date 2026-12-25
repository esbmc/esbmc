/* #10990: an error-checking mutex in a heap array refuses a lock by its owner
 * at another index expression that names it, and takes one at an index that
 * names another mutex. */
#include <pthread.h>
#include <stdlib.h>
#include <errno.h>
#include <assert.h>
pthread_mutex_t *ms;
long d;
int nondet_int();
void *t(void *arg)
{
  long i = (long)arg;
  pthread_mutex_lock(&ms[i]);
  int r = pthread_mutex_lock(&ms[i + d]);
  if (d == 0)
    assert(r == EDEADLK);
  else
  {
    assert(r == 0);
    pthread_mutex_unlock(&ms[i + d]);
  }
  pthread_mutex_unlock(&ms[i]);
  return 0;
}
int main()
{
  ms = malloc(2 * sizeof(pthread_mutex_t));
  if (!ms)
    return 0;
  d = nondet_int();
  if (d < 0 || d > 1)
    return 0;
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
  pthread_mutex_init(&ms[0], &attr);
  pthread_mutex_init(&ms[1], &attr);
  pthread_t a;
  pthread_create(&a, 0, t, (void *)0);
  pthread_join(a, 0);
  return 0;
}
