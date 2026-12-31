#include <assert.h>
#include <stddef.h>
struct in { int tag; int *p; };
struct out { int k; struct in s; };
size_t nondet_size(void);
int main(void)
{
  int a = 5;
  struct out parts[2] = {{0, {0, 0}}, {0, {0, 0}}};
  struct in q = {1, &a};
  size_t j = nondet_size();
  __ESBMC_assume(j < 2);
  parts[j].s = q;
  size_t i = nondet_size();
  __ESBMC_assume(i < 2);
  struct out r = parts[i];
  if (r.s.tag == 1)
    *r.s.p = 6;
  assert(a == 5 || i == j);
}
