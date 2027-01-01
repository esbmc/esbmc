#include <stdlib.h>

struct node
{
  int v;
  struct node *next;
};

/* The block is typed as bytes: malloc does not see the struct. */
static void *alloc(size_t n)
{
  return malloc(n);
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
