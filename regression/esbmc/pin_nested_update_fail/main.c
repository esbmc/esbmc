/* As pin_nested_update: the loop ends, and what is carried for the nested
 * symbolic write is the value written, not the one before it. */
#include <assert.h>
#include <stdlib.h>

struct node
{
  struct node *parent;
  unsigned len;
  unsigned char vals[4];
};

struct box
{
  struct node value;
};

unsigned char nondet_uchar(void);

int main(void)
{
  unsigned char x = nondet_uchar(), y = nondet_uchar();
  struct box *b = malloc(sizeof(struct box));
  __ESBMC_assume(b != NULL);
  b->value.parent = NULL;
  b->value.len = 3;
  b->value.vals[0] = x;
  b->value.vals[0] ^= y;
  unsigned n = 0;
  while (n < b->value.len)
    n++;
  assert(n == 3);
  assert(b->value.vals[0] == x);
  free(b);
  return 0;
}
