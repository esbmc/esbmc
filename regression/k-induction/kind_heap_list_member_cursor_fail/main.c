#include <stdlib.h>
struct node
{
  int v;
  struct node *next;
};

struct cursor
{
  int visited;
  struct node *at;
};

// As kind_heap_list_deep_node_fail, with the cursor in a struct member.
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
  struct cursor p = {0, a};
  while (p.at != 0)
  {
    __ESBMC_assert(p.at->v == 1, "every node holds 1");
    p.at = p.at->next;
  }
  return 0;
}
