// With pointer checks on, the step havocs q in the first loop and leaves s
// unresolved, so a havoc of *s reaches nothing and the step would prove
// a[0] < 3 (#9788).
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
  unsigned char *s = q;
  for (;;)
  {
    *s = *s + 1;
    assert(a[0] < 3);
  }
}
