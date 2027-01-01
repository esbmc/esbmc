#include <pthread.h>
int nondet_int(void);
int g;
void *t(void *arg)
{
  g = g + 1;
  g = g + 1;
  return 0;
}
int main(void)
{
  pthread_t p, q;
  int x = nondet_int();
  __ESBMC_assume(x > 0 && x < 100);
  __ESBMC_assert(x * 3 < 300, "x is below 100");
  pthread_create(&p, 0, t, 0);
  pthread_create(&q, 0, t, 0);
  pthread_join(p, 0);
  pthread_join(q, 0);
  __ESBMC_assert(g + x < 103, "g is at most 4");
  return 0;
}
