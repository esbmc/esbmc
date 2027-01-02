#include <assert.h>
#include <stdlib.h>

struct node
{
  struct node *next;
  int value;
};

int main(void)
{
  struct node *a = malloc(sizeof(struct node));
  struct node *b = malloc(sizeof(struct node));
  if (!a || !b)
    return 0;
  a->next = b;
  b->next = a;
  a->value = b->value = 0;
  struct node *p = a;
  for (int i = 0; i < 5; i++)
    p = p->next;
  p->value = 1;
  assert(b->value == 0);
}
