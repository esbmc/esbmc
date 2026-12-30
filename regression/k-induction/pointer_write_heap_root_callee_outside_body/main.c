// Every second iteration runs the block at far, laid out past the back edge, so
// the call there passes q in an iteration too: the loop's head havocs *b as well
// as *a.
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
  int odd = 0, n = 0;
  *a = *b = 0;
  while (nondet_int())
  {
    if (odd)
    {
      odd = 0;
      goto far;
    }
    odd = 1;
    set(a, 1);
    goto done;
  near:
    n++;
  done:;
  }
  return 0;
far:
  assert(*b != 2);
  set(b, *b + 1);
  goto near;
}
