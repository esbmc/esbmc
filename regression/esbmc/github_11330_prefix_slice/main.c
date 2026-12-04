#include <pthread.h>
int nondet_int();
int x;
void f(int v) { __ESBMC_assert(v > 0, "pos"); }
void *t(void *arg) { x = 1; return 0; }
int main()
{
  int y = nondet_int();
  __ESBMC_assume(y > 0 && y < 0);
  f(y);
  pthread_t th;
  pthread_create(&th, 0, t, 0);
  int z = nondet_int();
  __ESBMC_assume(z > 5);
  f(z);
  pthread_join(th, 0);
}
