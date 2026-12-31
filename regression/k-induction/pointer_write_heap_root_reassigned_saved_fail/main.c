// u keeps what p held before the loop, not what the body assigns p.
#include <stdlib.h>
#include <assert.h>
extern int nondet_int(void);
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
    *(int *)u = *b + 1;
  }
}
