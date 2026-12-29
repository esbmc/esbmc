#include <pthread.h>
#include <string.h>
int g, a[4];
unsigned long nondet_ulong(void);
void *t(void *arg)
{
  g = 1;
  return 0;
}
int main(void)
{
  pthread_t h;
  unsigned long k = nondet_ulong();
  __ESBMC_assume(k < 1000);
  int *p = a + k, *q;
  char b[sizeof p];
  memcpy(b, &p, sizeof p);
  pthread_create(&h, 0, t, 0);
  int x = g;
  memcpy(&q, b, sizeof q);
  __ESBMC_assert(q == p, "q is p");
  __ESBMC_assert(x == 0, "x is 0");
  return 0;
}
