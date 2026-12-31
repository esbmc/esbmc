#include <assert.h>
#include <pthread.h>
void __ESBMC_atomic_begin(void);
void __ESBMC_atomic_end(void);
void __ESBMC_assume(_Bool);
int nondet_int(void);
int g, a;
void *work(void *arg)
{
  g = 1;
  g = 2;
  return 0;
}
int main(void)
{
  pthread_t t;
  int c = nondet_int();
  pthread_create(&t, 0, work, 0);
  if (c)
  {
    __ESBMC_atomic_begin();
    a = 1;
    __ESBMC_assume(0);
    __ESBMC_atomic_end();
  }
  else
    assert(g != 1);
}
