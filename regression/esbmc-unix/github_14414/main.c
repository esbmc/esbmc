#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int x, y;
void *work(void *arg)
{
  *(int *)arg = 1;
  return 0;
}
int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, work, nondet_int() ? &x : &y);
  pthread_join(t, 0);
  assert(x + y == 1);
}
