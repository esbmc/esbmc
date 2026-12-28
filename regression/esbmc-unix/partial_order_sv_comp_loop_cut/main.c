/* From sv-benchmarks weaver/bench-exp1x3: --sv-comp turned on
 * --smt-symex-guard, whose solver missed that a join on a thread cut at its
 * loop bound does not return, so incremental BMC reported the claim at k = 1. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
unsigned x1, x2, n;
unsigned nondet_uint(void);
void *t1(void *arg)
{
  while (x1 < n)
    x1 = x1 + x1;
  return 0;
}
void *t2(void *arg)
{
  while (x2 < n)
    x2 = x2 + x2;
  return 0;
}
int main()
{
  x1 = nondet_uint();
  x2 = nondet_uint();
  n = nondet_uint();
  if (!(x1 == x2 && x1 > 0))
    abort();
  pthread_t a, b;
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x1 == x2);
  return 0;
}
