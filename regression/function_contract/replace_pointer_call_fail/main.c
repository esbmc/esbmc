int g;

void set(int v)
{
  __ESBMC_requires(v > 0);
  __ESBMC_assigns(g);
  __ESBMC_ensures(g == v);
  g = v;
}

int main()
{
  void (*f)(int) = set;

  set(1);
  g = 0;
  f(5);
  __ESBMC_assert(g == 0, "the call wrote g");
  f(0);
  return 0;
}
