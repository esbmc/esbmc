#include <pthread.h>
unsigned long long nondet_ull(void);
int g;
void *t(void *arg)
{
  g = 1;
  g = 2;
  return 0;
}
int main(void)
{
  unsigned long long a = nondet_ull(), b = nondet_ull();
  __ESBMC_assume(a > 1 && b > 1 && a < 4294967296ULL && b < 4294967296ULL);
  // Violated by a = 4294967291, b = 4294967279, too hard for the limit set.
  __ESBMC_assert(a * b != 18446743979220271189ULL, "no factors");
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  int s = g;
  __ESBMC_assert(s + (a > 1) <= 3, "s is at most 2");
  return 0;
}
