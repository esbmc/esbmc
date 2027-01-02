/* #13428: a claim reachable through a call keeps the k steps, which find it
 * violated. */
#include <assert.h>

extern int __VERIFIER_nondet_int(void);

static unsigned count;

static void bump(void)
{
  count++;
  assert(count < 3);
}

int main(void)
{
  while (__VERIFIER_nondet_int())
    bump();
  return 0;
}
