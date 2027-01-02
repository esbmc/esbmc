#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int x, y, d;
void *work(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, work, nondet_int() ? &x : &y);
  int r = y;
  d = 1;
  assert(r == 0);
}
