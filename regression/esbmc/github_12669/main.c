/* --sv-comp must not give --parallel-solving jobs one shared solver. */
#include <pthread.h>
int nondet_int();
int g;
void *t(void *a)
{
  g = 1;
  return 0;
}
int main()
{
  pthread_t th;
  pthread_create(&th, 0, t, 0);
  int a = nondet_int(), b = nondet_int(), c = nondet_int();
  __ESBMC_assert(a + b != 7 || c != 3 || g == 0 || g == 1, "p1");
  __ESBMC_assert(a * 3 != b || a < 100000, "p2");
  __ESBMC_assert(g <= 1, "p3");
  __ESBMC_assert(b - a != c || c != 5 || a != 1 || b == 6, "p4");
  __ESBMC_assert(g != 2, "p5");
  __ESBMC_assert(a != b || b != c || c != 9 || a == 9, "p6");
  pthread_join(th, 0);
  return 0;
}
