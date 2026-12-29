/* #10990: an error-checking mutex refuses a lock by its owner with EDEADLK
 * instead of waiting, so the owner goes on. */
#include <pthread.h>
#include <errno.h>
#include <assert.h>
pthread_mutex_t m;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  int r = pthread_mutex_lock(&m);
  assert(r != EDEADLK);
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
  pthread_mutex_init(&m, &attr);
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  return 0;
}
