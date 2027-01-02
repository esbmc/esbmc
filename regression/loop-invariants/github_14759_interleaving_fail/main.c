/* esbmc/esbmc#14759: the interleaving explored first violates only "s is 3"
   and "r is 3", against the weak invariant and never in one model. Setting one
   aside solves again; the next interleaving, which violates "x is 1" in the
   program itself, still needs the solver that symex encodes into. */
#include <pthread.h>
_Bool nondet_bool(void);
int x = 0;
void *t(void *a)
{
  x = 1;
  return 0;
}
int main(void)
{
  pthread_t p;
  int i = 0, s = 0, r = 0;
  pthread_create(&p, 0, t, 0);
  __ESBMC_assert(x == 1, "x is 1");
  pthread_join(p, 0);
  __ESBMC_loop_invariant(i >= 0);
  while (i < 3)
  {
    s++;
    r++;
    i++;
  }
  if (nondet_bool())
    __ESBMC_assert(s == 3, "s is 3");
  else
    __ESBMC_assert(r == 3, "r is 3");
  return 0;
}
