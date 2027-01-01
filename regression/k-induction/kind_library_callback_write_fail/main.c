#include <assert.h>
#include <stdlib.h>

struct text
{
  char *p;
};

// A library model whose loop writes through d and may call back. That no
// function reaches cb does not cover the write to *d.
static void copy(char *d, const char *s, void (*cb)(void))
{
__ESBMC_HIDE:;
  int i = 0;
  do
  {
    d[i] = s[i];
    if (cb)
      cb();
  } while (s[i++] != 0);
}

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
  copy(t->p, "abcde", 0);
  assert(t->p[0] == 'x' || t->p[1] == 'x' || t->p[2] == 'x');
}
