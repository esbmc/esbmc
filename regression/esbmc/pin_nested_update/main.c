/* A symbolic write two aggregates deep keeps the constants beside it, so a loop
 * that they bound ends without --unwind. */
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

struct boxes
{
  struct box item[2];
};

unsigned char nondet_uchar(void);
_Bool nondet_bool(void);

int main(void)
{
  unsigned char x = nondet_uchar(), y = nondet_uchar();
  struct box *b = malloc(sizeof(struct box));
  __ESBMC_assume(b != NULL);
  b->value.parent = NULL;
  b->value.len = 3;
  b->value.vals[1] = 7;
  b->value.vals[0] = x;
  b->value.vals[0] ^= y;
  unsigned n = 0;
  while (n < b->value.len)
    n++;
  assert(n == 3 && b->value.parent == NULL);
  assert(b->value.vals[0] == (x ^ y) && b->value.vals[1] == 7);

  /* A later write replaces the read that stands for the earlier one. */
  b->value.vals[0] ^= y;
  b->value.len = 2;
  for (n = 0; n < b->value.len; n++)
    ;
  assert(n == 2 && b->value.vals[0] == x);

  /* An array of them, and a write that only one branch makes. */
  static struct boxes c;
  c.item[1].value.len = 4;
  _Bool taken = nondet_bool();
  if (taken)
    c.item[1].value.vals[2] = x & y;
  for (n = 0; n < c.item[1].value.len; n++)
    ;
  assert(n == 4 && c.item[1].value.vals[2] == (taken ? x & y : 0));
  free(b);
  return 0;
}
