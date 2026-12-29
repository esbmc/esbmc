struct B
{
  int depth = 0;
  virtual void f(int n)
  {
    depth++;
    if (n)
      f(n - 1);
  }
};

int main()
{
  B b;
  b.f(2);
  __ESBMC_assert(b.depth == 2, "one call too few");
  return 0;
}
