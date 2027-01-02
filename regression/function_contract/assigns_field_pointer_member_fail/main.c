/* The clause names one member of what o->sub points at: another one may not be
 * written, and nor may o->sub itself. */
typedef struct { int a; int b; } Inner;
typedef struct { Inner *sub; int x; } Outer;

void write_sub_a(Outer *o, int v)
{
  __ESBMC_requires(__ESBMC_is_fresh(o, sizeof(*o)));
  __ESBMC_requires(__ESBMC_is_fresh(o->sub, sizeof(Inner)));
  __ESBMC_assigns(o->sub->a);
  __ESBMC_ensures(1);
  o->sub->a = v;
  o->sub->b = 42; /* not in __ESBMC_assigns */
  o->sub = (void *)0; /* not in __ESBMC_assigns */
}

int main()
{
  return 0;
}
