#include <stdlib.h>

int nondet_int(void);
typedef void *item_t[2];
typedef item_t *item_p;
static item_t list;

void append(int link, int term)
{
  item_p *cursor = (item_p *)&list[link];
  item_p item = malloc(sizeof *item);
  if (!item)
    abort();
  while (*cursor && (**cursor)[link] && nondet_int())
    cursor = (item_p *)&(**cursor)[link];
  (*item)[link] = *cursor;
  (*item)[term] = 0;
  *cursor = item;
  if (!(*item)[0])
    list[0] = item;
}

int main()
{
  int a = nondet_int() ? 0 : 1;
  append(a, !a);
  free(list[a]);
  list[0] = 0;
  list[1] = 0;
  a = nondet_int() ? 0 : 1;
  append(a, !a);
  a = nondet_int() ? 0 : 1;
  append(a, !a);
  return 0;
}
