#include <stdlib.h>

struct node
{
  int id;
  int link;
};

struct bucket
{
  int *head;
  unsigned count;
};

int main(void)
{
  struct bucket *b = malloc(32 * sizeof *b);
  struct node *u = malloc(sizeof *u);
  if (!b || !u)
    exit(1);

  b[1].count = 1;
  b[1].head = &u->link;
  b[30].count = 2;
  unsigned n = 0;
  while (b[1].count != 1)
    n++;
  while (b[30].count != 2)
    n++;

  __ESBMC_assert(n == 0, "neither loop is entered");
  __ESBMC_assert(b[1].head == &u->link, "the pointer is kept");
  free(b);
  free(u);
  return 0;
}
