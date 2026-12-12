/* The clause names sub-fields of a struct member reached through a pointer
 * parameter, l->end.v and so on, and the body writes exactly those. The rest
 * of l->end (owner) is untouched, so compliance holds (#11939). */
struct item
{
  int v;
  struct item *next;
  struct item *prev;
  void *owner;
};
struct list
{
  int n;
  struct item *idx;
  struct item end;
};

void init(struct list *l)
{
  __ESBMC_requires(l != 0);
  __ESBMC_assigns(l->idx, l->end.v, l->end.next, l->end.prev, l->n);
  __ESBMC_ensures(l->n == 0);
  l->idx = &l->end;
  l->end.v = -1;
  l->end.next = &l->end;
  l->end.prev = &l->end;
  l->n = 0;
}

int main(void)
{
  struct list x = {0};
  init(&x);
  return 0;
}
