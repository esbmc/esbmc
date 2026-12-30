// As pointer_write_heap_root_reassigned_saved_fail, writing through a callee's
// copy of the saved address.
#include <stdlib.h>
#include <assert.h>
extern int nondet_int(void);
void inc(unsigned long q)
{
  int *copy = (int *)q;
  *copy = *copy + 1;
}
int main()
{
  int *a = malloc(sizeof(int)), *b = malloc(sizeof(int));
  *a = *b = 0;
  int *p = b;
  unsigned long u = (unsigned long)p;
  while (nondet_int())
  {
    p = a;
    *p = 1;
    assert(*b != 5);
    inc(u);
  }
}
