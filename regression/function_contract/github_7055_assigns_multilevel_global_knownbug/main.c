/* The contract lets g point at no object, so *g is not checked, and
 * --no-pointer-check hides the invalid write. With __ESBMC_is_fresh(g,
 * sizeof(*g)) the write to g->x is reported: see
 * assigns_field_pointer_global_fail. */
typedef struct { int a; int b; } Inner;
typedef struct { Inner *sub; int x; } Outer;

Outer *g;

void write_sub_a(int v)
{
  __ESBMC_requires(g != (void *)0 && g->sub != (void *)0);
  __ESBMC_assigns(g->sub->a);
  __ESBMC_ensures(1);
  g->sub->a = v;
  g->x = 99; /* not in __ESBMC_assigns */
}

int main()
{
  return 0;
}
