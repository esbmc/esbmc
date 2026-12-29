/* #10990: a trylock that returns 0 holds the mutex, so no update is lost. */
#include <pthread.h>
#include <errno.h>
#include <assert.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x, done1, done2;
void *t(void *a)
{
  int r = pthread_mutex_trylock(&m);
  assert(r == 0 || r == EBUSY);
  if (r == 0)
  {
    int tmp = x;
    x = tmp + 1;
    done1 = 1;
    pthread_mutex_unlock(&m);
  }
  return 0;
}
void *u(void *a)
{
  if (pthread_mutex_trylock(&m) == 0)
  {
    int tmp = x;
    x = tmp + 1;
    done2 = 1;
    pthread_mutex_unlock(&m);
  }
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, u, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == done1 + done2);
  return 0;
}
