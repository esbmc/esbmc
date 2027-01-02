#include <assert.h>
#include <stdlib.h>

struct node
{
  int v;
  struct node *next;
};

int main(void)
{
  struct node *b = malloc(sizeof *b), *a = malloc(sizeof *a);
  __ESBMC_assume(a != 0 && b != 0);
  a->v = 1;
  a->next = b;
  b->v = 1;
  b->next = 0;
  struct node *p = a;
  while (p->v != 0)
    p = p->next;
  assert(p == b);
}
