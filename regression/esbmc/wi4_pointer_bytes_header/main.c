#include <stdlib.h>

struct node
{
  int v;
  struct node *next;
};

/* The caller's block starts after a header, as in a reference-counted heap. */
static void *alloc(size_t n)
{
  return (char *)malloc(n + 16) + 16;
}

int main()
{
  struct node *head = NULL;
  for (int i = 1; i <= 3; i++)
  {
    struct node *n = alloc(sizeof(struct node));
    n->v = i;
    n->next = head;
    head = n;
  }

  int sum = 0;
  /* No --unwind: the walk ends only if the pointers read back are known. */
  for (struct node *p = head; p != NULL; p = p->next)
    sum += p->v;
  __ESBMC_assert(sum == 6, "sum");
}
