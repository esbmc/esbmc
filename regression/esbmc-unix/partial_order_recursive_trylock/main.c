/* #10990: a trylock of a recursive mutex its owner holds nests and returns
 * 0, and the mutex stays held after one unlock. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m;
int x;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  int r = pthread_mutex_trylock(&m);
  assert(r == 0);
  pthread_mutex_unlock(&m);
  int v = x;
  x = v + 1;
  pthread_mutex_unlock(&m);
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
  assert(x == 2);
  return 0;
}
