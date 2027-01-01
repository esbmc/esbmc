/* The contract says nothing of o->other, so it may point anywhere, into the
 * middle of an object too. The body keeps to the clause. */
typedef struct { int a; int b; } Inner;
typedef struct { Inner *sub; int x; Inner *other; } Outer;

void write_sub_a(Outer *o, int v)
{
  __ESBMC_requires(__ESBMC_is_fresh(o, sizeof(*o)));
  __ESBMC_requires(__ESBMC_is_fresh(o->sub, sizeof(Inner)));
  __ESBMC_assigns(o->sub->a);
  __ESBMC_ensures(1);
  o->sub->a = v;
}

int main()
{
  return 0;
}
