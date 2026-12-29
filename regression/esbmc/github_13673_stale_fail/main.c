#include <stdlib.h>

int nondet_int(void);
typedef int *cell_t;
static void *list[2];

static void store(int i, int *p)
{
  cell_t *cursor = (cell_t *)&list[i];
  *cursor = p;
}

int main()
{
  int i = nondet_int() ? 0 : 1;
  int *p = malloc(sizeof *p);
  if (!p)
    abort();
  store(i, p);
  free(p);
  int *q = malloc(sizeof *q);
  if (!q)
    abort();
  *q = 1;
  int j = nondet_int() ? 0 : 1;
  store(j, q);
  cell_t *cursor = (cell_t *)&list[i];
  return **cursor;
}
