/* The contract lets o->sub point at no object, so the members behind it are
 * not checked, and --no-pointer-check hides the invalid write. With
 * __ESBMC_is_fresh(o->sub, sizeof(Inner)) the write to o->sub->b is reported:
 * see assigns_field_pointer_member_fail. */
typedef struct { int a; int b; } Inner;
typedef struct { Inner *sub; int x; } Outer;

void write_sub_a(Outer *o, int v)
{
  __ESBMC_requires(__ESBMC_is_fresh(o, sizeof(*o)));
  __ESBMC_requires(o != (void *)0 && o->sub != (void *)0);
  __ESBMC_assigns(o->sub->a);
  __ESBMC_ensures(1);
  o->sub->a = v;
  o->sub->b = 42; /* not in __ESBMC_assigns */
}

int main()
{
  return 0;
}
