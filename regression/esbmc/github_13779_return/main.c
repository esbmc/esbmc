int calls;

void f(int n)
{
  if (n)
  {
    f(n - 1);
    calls = calls + 1;
  }
}

int main(void)
{
  f(2);
  __ESBMC_assert(calls == 2, "one count per call");
  return 0;
}
