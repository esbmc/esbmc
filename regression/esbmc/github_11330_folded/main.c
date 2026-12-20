#include <pthread.h>

int nondet_int();
int x;

void f(int v)
{
  __ESBMC_assert(v > 0, "pos");
}

void *task(void *arg)
{
  x = 1;
  return NULL;
}

int main()
{
  f(5);
  int y = nondet_int();
  __ESBMC_assume(y > 0 && y < 0);
  f(y);
  pthread_t th;
  pthread_create(&th, NULL, task, NULL);
  int z = x;
  pthread_join(th, NULL);
}
