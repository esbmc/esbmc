// A NaN member the body leaves alone is unchanged, though NaN != NaN.
struct sub
{
  int a;
  double d;
};
struct sub s0;
struct sub *g = &s0;

void f(void)
{
  __ESBMC_assigns(g->a);
  g->a = 1;
}

int main(void)
{
  s0.d = __builtin_nan("");
  f();
  return 0;
}
