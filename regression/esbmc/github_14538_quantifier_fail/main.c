#include <assert.h>

struct node
{
  int value;
  struct node *next;
} nodes[3];
int i;

int main(void)
{
  struct node *p = nodes;
  nodes[0].next = &nodes[0];
  nodes[1].next = &nodes[1];
  nodes[2].next = &nodes[2];
  nodes[2].value = 9;
  i = 1; // not the i that the quantifier binds
  assert(__ESBMC_forall(&i, !(i >= 0 && i < 3) || p[i].next->value == 0));
  return 0;
}
