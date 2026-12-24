// Writing -0.0 over 0.0 changes the member, though -0.0 == 0.0.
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
  g->d = -0.0;
}

int main(void)
{
  f();
  return 0;
}
