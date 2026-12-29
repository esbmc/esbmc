#include <pthread.h>

int nondet_int();

void f(int v)
{
  __ESBMC_assert(v != -5, "pos");
}

void *task(void *arg)
{
  int z = nondet_int();
  __ESBMC_assume(z > 0);
  f(z);
  return NULL;
}

int main()
{
  pthread_t th;
  int y = nondet_int();
  __ESBMC_assume(y > 0);
  pthread_create(&th, NULL, task, NULL);
  pthread_join(th, NULL);
  __ESBMC_assume(y < 0);
  f(y);
}
