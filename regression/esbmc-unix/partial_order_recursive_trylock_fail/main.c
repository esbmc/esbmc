/* #10990: a trylock of a recursive mutex that another thread holds finds it
 * busy. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m;
void *t(void *arg)
{
  int r = pthread_mutex_trylock(&m);
  if (r == 0)
  {
    r = pthread_mutex_trylock(&m);
    assert(r == 0);
    pthread_mutex_unlock(&m);
    pthread_mutex_unlock(&m);
  }
  assert(r == 0);
  return 0;
}
int main()
{
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
