#include <pthread.h>

int nondet_int();
int y;

void f(int v)
{
  __ESBMC_assert(v != -5, "pos");
}

void *task(void *arg)
{
  __ESBMC_assume(y < 0);
  return NULL;
}

int main()
{
  y = nondet_int();
  int z = nondet_int();
  __ESBMC_assume(y > 0);
  __ESBMC_assume(z > 5);
  pthread_t th;
  pthread_create(&th, NULL, task, NULL);
  if (y > 3)
    __ESBMC_assume(0);
  f(y);
  pthread_join(th, NULL);
  f(z);
}
