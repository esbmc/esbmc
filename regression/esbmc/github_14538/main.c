#include <assert.h>

struct node
{
  unsigned long status;
  struct node *parent;
  int extra;
} nodes[3];

int main(void)
{
  nodes[1].parent = &nodes[0];
  nodes[2].parent = &nodes[1];
  struct node *n = &nodes[2];

  n->status++;
  n->parent->status++;
  n->parent->status++;
  n->parent->parent->status++;
  assert(nodes[0].status == 1 && nodes[1].status == 2);
  return 0;
}
