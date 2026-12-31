/* #10990: an error-checking mutex refuses an unlock by a thread that does
 * not hold it with EPERM, and its holder keeps it. */
#include <pthread.h>
#include <errno.h>
#include <assert.h>
pthread_mutex_t m;
int x;
void *holder(void *arg)
{
  pthread_mutex_lock(&m);
  x = 1;
  assert(x == 1);
  pthread_mutex_unlock(&m);
  return 0;
}
void *intruder(void *arg)
{
  int r = pthread_mutex_unlock(&m);
  assert(r == EPERM);
  pthread_mutex_lock(&m);
  x = 2;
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
  pthread_create(&a, 0, holder, 0);
  pthread_create(&b, 0, intruder, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
