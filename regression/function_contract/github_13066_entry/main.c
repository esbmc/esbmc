// The clause names what g->sub denotes on entry, s0, even once g->sub moves.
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
  struct sub *entry = g->sub;
  g->sub = &s1;
  entry->a = 1;
}

int main(void)
{
  f();
  return 0;
}
