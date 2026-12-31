// tab[i]->sub->a is listed and b is not, so writing b breaks the frame.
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
struct obj *tab[2] = {&o0, &o0};
int i = 1, n;

void f(void)
{
  __ESBMC_assigns(n, tab[i]->sub->a);
  tab[i]->sub->b = 1;
}

int main(void)
{
  f();
  return 0;
}
