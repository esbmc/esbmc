typedef struct
{
  int a;
} Inner;
typedef struct
{
  Inner *sub;
  char c;
  int x, y, arr[3];
} Outer;

Outer *g, o2, *other = &o2;

void set(int v)
{
  __ESBMC_requires(g != (void *)0 && g->sub != (void *)0);
  __ESBMC_assigns(g->sub->a, g->x, g->arr[1], o2.x);
  __ESBMC_ensures(g->x == v);
  g->sub->a = v;
  g->x = v;
  g->arr[1] = v;
  o2.x = v; /* also *other, which the clause does not mention */
}

int main()
{
  Inner i = {1};
  Outer o = {&i, 'c', 2, 3, {4, 5, 6}};
  g = &o;
  set(7);
  return 0;
}
