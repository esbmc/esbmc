#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int x, y;
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
void *work(void *arg)
{
  int *p = arg;
  *p = 2;
  int r = *p;
  assert(r == 2);
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, work, nondet_int() ? &x : &y);
  y = 1;
  pthread_join(t, 0);
}
