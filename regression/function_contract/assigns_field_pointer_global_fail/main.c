/* As assigns_field_pointer_member_fail, from a global pointer. */
typedef struct { int a; int b; } Inner;
typedef struct { Inner *sub; int x; } Outer;

Outer *g;

void write_sub_a(int v)
{
  __ESBMC_requires(__ESBMC_is_fresh(g, sizeof(*g)));
  __ESBMC_requires(__ESBMC_is_fresh(g->sub, sizeof(Inner)));
  __ESBMC_assigns(g->sub->a);
  __ESBMC_ensures(1);
  g->sub->a = v;
  g->sub->b = 42; /* not in __ESBMC_assigns */
  g->x = 99; /* not in __ESBMC_assigns */
}

int main()
{
  return 0;
}
