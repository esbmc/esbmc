/* #10990: unlocking a recursive mutex as many times as it was locked frees
 * it, so the update after the outer unlock may be lost. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m;
int x;
void *t(void *arg)
{
  pthread_mutex_lock(&m);
  pthread_mutex_lock(&m);
  int v = x;
  pthread_mutex_unlock(&m);
  pthread_mutex_unlock(&m);
  x = v + 1;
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
