// The call through f passes a bound that no direct call shows.
int count(int n)
{
  int c = 0;
  for (int i = 0; i < n; i++)
    c++;
  return c;
}

int main(void)
{
  int (*f)(int) = count;
  int first = count(2);
  __ESBMC_assert(first != 2 || f(4) != 4, "f runs the loop 4 times");
  return 0;
}
