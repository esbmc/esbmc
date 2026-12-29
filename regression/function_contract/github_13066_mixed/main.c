// Members of s0 and s1 named directly, through a pointer, a cast and a nested
// member, next to a whole object named as *h.
struct in
{
  int p;
  int q;
};
struct sub
{
  int a;
  int b;
  struct in n;
};
struct sub s0, s1;
struct sub *g = &s0;
void *v = &s1;
struct in i0;
struct in *h = &i0;

void f(void)
{
  __ESBMC_assigns(s0.b, g->a, g->n.p, ((struct sub *)v)->a, *h);
  g->a = 1;
  s0.b = 2;
  g->n.p = 3;
  s1.a = 4;
  i0.q = 5;
}

int main(void)
{
  f();
  return 0;
}
