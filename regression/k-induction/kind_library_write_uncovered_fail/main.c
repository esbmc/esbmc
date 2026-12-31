#include <assert.h>
#include <stdlib.h>
#include <string.h>

struct text
{
  char *p;
};

// k-induction cannot havoc what strcpy writes through t->p, so its step sees at
// most one new character at k = 2 and must not decide: the copy changes three.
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
  assert(t->p[0] == 'x' || t->p[1] == 'x' || t->p[2] == 'x');
}
