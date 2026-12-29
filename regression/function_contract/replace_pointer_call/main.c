int g;

void set(int v)
{
  __ESBMC_requires(v > 0);
  __ESBMC_assigns(g);
  __ESBMC_ensures(g == v);
  g = v;
}

int next(int v)
{
  __ESBMC_ensures(__ESBMC_return_value > v);
  return v + 1;
}

void neg(int v)
{
  g = -v;
}

void (*const table[2])(int) = {neg, set};

int main()
{
  int (*f)(int) = next;

  set(1);
  table[1](5);
  __ESBMC_assert(g == 5, "ensures of set");
  table[0](5);
  __ESBMC_assert(g == -5, "neg has no contract");
  __ESBMC_assert(f(3) > 3, "ensures of next");
  return 0;
}
