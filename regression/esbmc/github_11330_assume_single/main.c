#include <pthread.h>

int nondet_int();
int a, b;

void *task(void *arg)
{
  if (nondet_int())
  {
    ++a;
    ++b;
    __ESBMC_assume(0);
  }
  return NULL;
}

int main()
{
  pthread_t th;
  pthread_create(&th, NULL, task, NULL);
  pthread_join(th, NULL);
  __ESBMC_assert(a == b, "end");
}
