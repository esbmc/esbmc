// As pointer_write_heap_root_reassigned_exit_fail, but one path after the loop
// assigns p before the write.
#include <stdlib.h>
#include <assert.h>
extern int nondet_int(void);
int *d, *e;
unsigned n;
void step(void)
{
  int *p = d;
  int j = nondet_int();
  while (j > 0)
  {
    p = e;
    *p = 1;
    j = 0;
  }
  if (nondet_int())
    p = e;
  if (n == 3)
    *p = 10;
}
int main()
{
  d = malloc(sizeof(int));
  e = malloc(sizeof(int));
  *d = 0;
  while (n < 6)
  {
    *d = 0;
    step();
    assert(*d != 10);
    n++;
  }
}
