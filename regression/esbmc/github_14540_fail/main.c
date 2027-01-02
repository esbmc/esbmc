#include <assert.h>

struct node
{
  struct node *parent;
  _Bool leaf;
};

struct node nodes[2];

int main(void)
{
  nodes[0].parent = 0;
  nodes[0].leaf = 0;
  nodes[1].parent = &nodes[0];
  nodes[1].leaf = 1;
  struct node *p = nodes;
  unsigned count = 0;
  for (unsigned i = 0; i < 2; i++)
    if (p[i].leaf)
      count++;
  assert(count == 2);
  return 0;
}
