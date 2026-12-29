#include <assert.h>
#include <stdio.h>

int main(void)
{
  int constant = fprintf(stderr, "x");
  assert(constant < 0 || constant == 1);
  int nondet_int(void);
  int nondet = fprintf(stderr, "%d", nondet_int());
  assert(nondet < 0 || (nondet >= 1 && nondet <= 11));
  assert(printf("x") == 1);
}
