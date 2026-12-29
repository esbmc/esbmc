// The clause names g->sub->a only, so writing g->sub->b breaks the frame.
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
struct sub s0;
struct obj o0 = {0, &s0};
struct obj *g = &o0;

void f(void)
{
  __ESBMC_assigns(g->sub->a);
  g->sub->b = 1;
}

int main(void)
{
  f();
  return 0;
}
