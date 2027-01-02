#include <assert.h>

int *nondet_pointer(void);

// No object flows into p, so the base case drops these writes too, and they do
// not cost the proof.
int main(void)
{
  int *p = nondet_pointer();
  *p = 1;
  __ESBMC_havoc_object(p);
  for (unsigned i = 0;; i = (i + 1) % 3)
    assert(i < 3);
}
