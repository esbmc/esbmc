/* #10990: a lock of an error-checking mutex by its owner returns EDEADLK,
 * and a thread that then returns without unlocking keeps the other thread
 * waiting forever. */
#include <pthread.h>
#include <errno.h>
pthread_mutex_t m;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  if (pthread_mutex_lock(&m) == EDEADLK)
    return 0;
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
  return 0;
}
