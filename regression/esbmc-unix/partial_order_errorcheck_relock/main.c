/* #10990: an error-checking mutex refuses a lock by its owner with EDEADLK,
 * and the owner keeps the mutex, so the updates stay exclusive. */
#include <pthread.h>
#include <errno.h>
#include <assert.h>
pthread_mutex_t m;
int x;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  int r = pthread_mutex_lock(&m);
  assert(r == EDEADLK);
  x = x + 1;
  pthread_mutex_unlock(&m);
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
  assert(x == 2);
  return 0;
}
