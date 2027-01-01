#include <assert.h>
#include <stdlib.h>
#include <string.h>

struct text
{
  char *p;
};

// The counterpart of kind_library_write_uncovered_fail: the claim holds, and
// with the step disabled the forward condition proves it once strcpy is
// unrolled.
int main(void)
{
  struct text *t = malloc(sizeof *t);
  if (!t)
    return 0;
  t->p = malloc(8);
  if (!t->p)
    return 0;
  t->p[0] = 'x';
  t->p[1] = 'x';
  t->p[2] = 'x';
  strcpy(t->p, "abcde");
  assert(t->p[0] == 'a' && t->p[1] == 'b' && t->p[2] == 'c');
}
