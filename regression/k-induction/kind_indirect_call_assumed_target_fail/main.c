#include <assert.h>

typedef void (*handler)(void);
handler nondet_handler(void);

void h(void)
{
  assert(0);
}

// Only the assumption gives the pointer a target, and the havoc of the loop
// drops it.
int main(void)
{
  handler a = nondet_handler();
  __ESBMC_assume(a == h);
  handler b = a;
  for (int i = 0; i < 6; i++)
  {
    handler t = a;
    a = b;
    b = t;
  }
  a();
}
