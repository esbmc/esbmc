#include <stdint.h>
#include <stdlib.h>

int nondet_int(void);
static void *list[2];

static int **cell(int i)
{
  return (int **)&list[i];
}

int main()
{
  int i = nondet_int() ? 0 : 1;
  int *p = malloc(sizeof *p);
  if (!p)
    abort();
  free(p);
  int *q = malloc(sizeof *q);
  if (!q)
    abort();
  *cell(!i) = q;
  *cell(i) = p;
  if ((uintptr_t)*cell(!i) == (uintptr_t)*cell(i))
    return **cell(i);
  return 0;
}
