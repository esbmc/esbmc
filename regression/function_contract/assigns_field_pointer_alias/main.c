/* o->other is another name of the object whose member the clause names. */
typedef struct { int a; int b; } Inner;
typedef struct { Inner *sub; int x; Inner *other; } Outer;

void write_sub_a(Outer *o, int v)
{
  __ESBMC_requires(__ESBMC_is_fresh(o, sizeof(*o)));
  __ESBMC_requires(__ESBMC_is_fresh(o->sub, sizeof(Inner)));
  __ESBMC_requires(o->other == o->sub);
  __ESBMC_assigns(o->sub->a);
  __ESBMC_ensures(1);
  o->sub->a = v;
}

int main()
{
  return 0;
}
