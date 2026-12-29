// The array is written at 1 before 0, and the thread reads it through pp.
#include <assert.h>
#include <pthread.h>
unsigned nondet_uint(void);
int g0, g1;
int **pp;
void *writer(void *arg)
{
  *pp[1] = 1;
  *pp[0] = 1;
  return 0;
}
int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n >= 2 && n <= 3);
  int *arr[n];
  arr[1] = &g1;
  arr[0] = &g0;
  pp = arr;
  pthread_t t;
  pthread_create(&t, 0, writer, 0);
  pthread_join(t, 0);
  assert(g0 == 1 && g1 == 0);
  return 0;
}
