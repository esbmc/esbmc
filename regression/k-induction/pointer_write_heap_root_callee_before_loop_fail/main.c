// u holds what the call before the loop returned, so the trace has to follow
// that call although it is outside the loop: earlier iterations have counted
// *b up.
#include <stdlib.h>
#include <assert.h>
extern int nondet_int(void);
unsigned long address(int *q)
{
  int *copy = q;
  return (unsigned long)copy;
}
int main()
{
  int *b = malloc(sizeof(int));
  *b = 0;
  unsigned long u = address(b);
  while (nondet_int())
  {
    assert(*b != 5);
    *(int *)u = *b + 1;
  }
}
