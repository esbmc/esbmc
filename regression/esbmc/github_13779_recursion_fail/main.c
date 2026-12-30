int depth;

void f(int n)
{
  if (n)
  {
    depth = depth + 1;
    f(n - 1);
  }
}

int main(void)
{
  f(2);
  __ESBMC_assert(depth == 3, "one count per call");
  return 0;
}
