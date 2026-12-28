// The clause names s0.a, what g->sub->a denotes on entry, so s1.a is not listed.
struct sub
{
  int a;
  int b;
};
struct obj
{
  int x;
  struct sub *sub;
};
struct sub s0, s1;
struct obj o0 = {0, &s0};
struct obj *g = &o0;

void f(void)
{
  __ESBMC_assigns(g->sub, g->sub->a);
  g->sub = &s1;
  g->sub->a = 1;
}

int main(void)
{
  f();
  return 0;
}
