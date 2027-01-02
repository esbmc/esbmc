// #13479: a zero memset over a pointer field gives the null pointer, so the
// assertion simplifies away instead of reaching the solver.
#include <assert.h>
#include <string.h>

struct node
{
  struct node *next, *prev;
};

int main(void)
{
  struct node n;
  memset(&n, 0, sizeof n);
  assert(n.next == 0 && n.prev == 0);
}
