#include <pthread.h>

int nondet_int();
int a, b;

void *task(void *arg)
{
  int n = nondet_int();
  ++a;
  __ESBMC_assume(n > 0 && n < 0);
  ++b;
  __ESBMC_assert(n + a != 5 + b, "dead");
  return NULL;
}

int main()
{
  pthread_t th;
  pthread_create(&th, NULL, task, NULL);
  pthread_join(th, NULL);
}
