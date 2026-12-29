// Each loop passes set its own pointer: one loop's trace of q ignores the call
// the other makes.
#include <stdlib.h>
#include <assert.h>
extern int nondet_int(void);
void set(int *q, int v)
{
  int *copy = q;
  *copy = v;
}
int main()
{
  int *a = malloc(sizeof(int)), *b = malloc(sizeof(int));
  int *p, *r;
  int n = 0, ok = 1;
  *a = *b = 0;
  while (nondet_int())
  {
    p = a;
    set(p, 1);
  }
  while (nondet_int())
  {
    r = b;
    set(r, n);
    if (n < 5)
      n++;
  }
  assert(ok);
}
