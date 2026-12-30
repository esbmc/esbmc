// As pointer_write_heap_root_callee_two_loops, but the second loop
// counts *b up.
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
  *a = *b = 0;
  while (nondet_int())
  {
    p = a;
    set(p, 1);
  }
  while (nondet_int())
  {
    r = b;
    assert(*b != 5);
    set(r, *b + 1);
  }
}
