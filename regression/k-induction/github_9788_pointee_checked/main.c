// With pointer checks on, s holds a at the loop head whatever the first loop
// does, so the step havocs a[0] through s and proves the bound (#9788).
#include <stdlib.h>
#include <assert.h>
extern int __VERIFIER_nondet_int(void);
int main()
{
  unsigned char *a = malloc(4);
  unsigned char *b = malloc(4);
  a[0] = 0;
  unsigned char *q = a;
  while (__VERIFIER_nondet_int())
    q = b;
  unsigned char *s = a;
  for (;;)
  {
    *s = *s % 3;
    assert(*s < 3);
  }
}
