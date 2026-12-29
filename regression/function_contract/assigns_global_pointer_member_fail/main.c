typedef struct
{
  int a;
} Inner;
typedef struct
{
  Inner *sub;
  int x, y;
} Outer;

Outer *g;

void set(int v)
{
  __ESBMC_requires(g != (void *)0 && g->sub != (void *)0);
  __ESBMC_assigns(g->sub->a, g->x);
  __ESBMC_ensures(g->x == v);
  g->sub->a = v;
  g->x = v;
  g->y = v; /* not in the assigns clause */
}

int main()
{
  Inner i = {1};
  Outer o = {&i, 2, 3};
  g = &o;
  set(7);
  return 0;
}
