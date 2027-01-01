#include <stdlib.h>
struct node
{
  int v;
  struct node *next;
};

// The step must not take p to be the node it holds before the loop: the last
// node is reached only after three iterations (#7964 with a heap list).
int main(void)
{
  struct node *a = malloc(sizeof *a), *b = malloc(sizeof *b);
  struct node *c = malloc(sizeof *c), *d = malloc(sizeof *d);
  if (!a || !b || !c || !d)
    return 0;
  a->v = 1;
  a->next = b;
  b->v = 1;
  b->next = c;
  c->v = 1;
  c->next = d;
  d->v = 7;
  d->next = 0;
  struct node *p = a;
  while (p != 0)
  {
    __ESBMC_assert(p->v == 1, "every node holds 1");
    p = p->next;
  }
  return 0;
}
