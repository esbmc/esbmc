#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int x, y;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *work(void *arg)
{
  int *p = arg;
  pthread_mutex_lock(&m);
  *p = 2;
  int r = *p;
  pthread_mutex_unlock(&m);
  assert(r == 2);
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, work, nondet_int() ? &x : &y);
  pthread_mutex_lock(&m);
  y = 1;
  pthread_mutex_unlock(&m);
  pthread_join(t, 0);
}
