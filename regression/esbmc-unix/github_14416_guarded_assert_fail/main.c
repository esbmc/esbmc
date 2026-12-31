#include <assert.h>
#include <pthread.h>
int nondet_int(void);
int x, y;
void *work(void *arg)
{
  if (x == 1)
  {
    int a = y;
    assert(a != 1);
  }
  return 0;
}
int main(void)
{
  pthread_t t;
  int c = nondet_int();
  x = nondet_int();
  __ESBMC_assume(x != 1);
  pthread_create(&t, 0, work, 0);
  x = 1;
  if (c)
    assert(c);
  y = 1;
}
