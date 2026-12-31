/* #10990: a trylock of an error-checking mutex its owner holds finds it
 * busy. */
#include <pthread.h>
#include <errno.h>
#include <assert.h>
pthread_mutex_t m;
void *t(void *arg)
{
  if (pthread_mutex_trylock(&m) == 0)
  {
    assert(pthread_mutex_trylock(&m) == EBUSY);
    pthread_mutex_unlock(&m);
  }
  return 0;
}
int main()
{
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
  pthread_mutex_init(&m, &attr);
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
