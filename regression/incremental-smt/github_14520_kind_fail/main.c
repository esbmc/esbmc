#include <pthread.h>
int nondet_int(void);
int g;
void *t(void *arg)
{
  g = 1;
  g = 2;
  return 0;
}
int main(void)
{
  pthread_t p;
  int x = nondet_int();
  __ESBMC_assume(x >= 0 && x <= 3);
  pthread_create(&p, 0, t, 0);
  int s = g;
  __ESBMC_assert(s + x != 4, "s is not 1 or 2 with x at most 3");
  return 0;
}
