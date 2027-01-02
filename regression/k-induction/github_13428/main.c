/* #13428: a program with no claim holds at every k, so k-induction answers at
 * once instead of unwinding a loop whose inductive step is disabled. */
#include <stdlib.h>

extern int __VERIFIER_nondet_int(void);

struct state
{
  unsigned *buf;
};

int main(void)
{
  struct state *s = malloc(sizeof *s);
  if (!s)
    return 0;
  s->buf = malloc(4 * sizeof(unsigned));
  if (!s->buf)
    return 0;
  while (__VERIFIER_nondet_int())
    s->buf[__VERIFIER_nondet_int() & 3] += 1u;
  return 0;
}
