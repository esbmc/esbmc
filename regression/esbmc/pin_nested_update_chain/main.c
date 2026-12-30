/* Writes at each depth of one object. Only the newest update of a member is
 * kept; walking all of them makes each write cost the object's whole history,
 * and this takes minutes instead of a second. */
#include <assert.h>
#include <stdlib.h>

struct s0
{
  int h;
  unsigned len;
};
struct s1
{
  struct s0 t;
  int h;
};
struct s2
{
  struct s1 t;
  int h;
};
struct s3
{
  struct s2 t;
  int h;
};
struct s4
{
  struct s3 t;
  int h;
};

int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  __ESBMC_assume(x > 0 && x < 100);
  struct s4 *q = malloc(sizeof(*q));
  __ESBMC_assume(q != NULL);
  q->t.t.t.t.len = 400;
  for (unsigned i = 0; i < q->t.t.t.t.len; i++)
  {
    q->h = x + i;
    q->t.h = x + i;
    q->t.t.h = x + i;
    q->t.t.t.h = x + i;
    q->t.t.t.t.h = x + i;
  }
  assert(q->h == x + 399 && q->t.t.t.t.h == x + 399);
  free(q);
  return 0;
}
