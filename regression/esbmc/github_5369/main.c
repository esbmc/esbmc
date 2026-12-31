/* Reads of one field through an unresolvable pointer agree, whether the path
 * between them branches or writes only locals no pointer can reach (#5369). */
#include <assert.h>

struct node
{
  int tag;
  const void *field;
  struct node *next;
};
struct node *nondet_node(void);
_Bool nondet_bool(void);
int nondet_int(void);

int main(void)
{
  struct node *p = nondet_node();
  int i = nondet_int();
  __ESBMC_assume(i >= 0 && i < 4);

  const void *a = p->field;
  int element = p[i].tag;
  int deep = p->next->tag;
  if (nondet_bool())
    i++;
  else
    element = p[i].tag;
  const void *b = p->field;

  assert(a == b);
  assert(deep == p->next->tag);
  return 0;
}
