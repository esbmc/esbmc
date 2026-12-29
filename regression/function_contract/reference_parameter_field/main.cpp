struct A
{
  int x, y;
};

// k may be a.x, which the clause lists
void inc(A &a, const int &k)
{
  __ESBMC_requires(k > 0 && k < 10 && a.x > 0 && a.x < 100);
  __ESBMC_assigns(a.x);
  __ESBMC_ensures(a.x > 0);
  a.x = a.x + 1;
}

int main()
{
  return 0;
}
