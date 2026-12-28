// g->n.p is listed and g->n.q is not, so the write to g->n.q breaks the frame.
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
  g->n.q = 3;
  s1.a = 4;
  i0.q = 5;
}

int main(void)
{
  f();
  return 0;
}
