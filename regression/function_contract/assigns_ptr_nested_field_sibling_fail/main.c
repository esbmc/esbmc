/* Every target on l is nested (l->end.v): the other fields of *l, here l->n,
 * must still be held unchanged. */
struct item
{
  int v;
  int w;
};
struct list
{
  int n;
  struct item end;
};

void set_end(struct list *l)
{
  __ESBMC_requires(l != 0);
  __ESBMC_assigns(l->end.v);
  l->end.v = 1;
  l->n = 7;
}

int main(void)
{
  struct list x = {0};
  set_end(&x);
  return 0;
}
