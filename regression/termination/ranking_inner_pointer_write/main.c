// The inner loop leaves *q <= 0, which falsifies the outer guard.
#include <stdlib.h>
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int *p = alloca(sizeof(int));
  int *q = alloca(sizeof(int));
  *p = __VERIFIER_nondet_int();
  *q = __VERIFIER_nondet_int();
  while (*p == *q && *p > 0)
  {
    while (*q > 0)
    {
      *p = *p - 1;
      *q = *q - 1;
    }
  }
  return 0;
}
