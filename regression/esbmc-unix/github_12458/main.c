/* esbmc/esbmc#12458: the base-case cut-loop recorder of the parallel driver
   dereferenced the runtime equation that --smt-symex-* need. */
#include <assert.h>

int nondet_int(void);

int main(void)
{
  unsigned x = 0;
  assert(x % 2 == 0);
  while (nondet_int())
  {
    x += 2;
    assert(x % 2 == 0);
  }
  return 0;
}
