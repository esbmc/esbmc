#include <assert.h>
#include <stdlib.h>

// The havoc of the loop leaves symex no object for the write after it in the
// inductive step. Dropping the write there proved this at k = 2.
int main(void)
{
  int *a = malloc(sizeof(int)), *b = malloc(sizeof(int));
  if (!a || !b)
    return 0;
  *b = 0;
  int *p = a, *q = b;
  for (int i = 0; i < 5; i++)
  {
    int *t = p;
    p = q;
    q = t;
  }
  *p = 1;
  assert(*b == 0);
}
