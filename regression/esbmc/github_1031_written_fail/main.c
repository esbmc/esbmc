// #1031: the bound changes inside the loop, so it is not a constant and the
// loop runs 4 times, not 10.
int main()
{
  int N = 10;
  int n = 0;
  for (int i = 0; i < N; i++)
  {
    n++;
    if (i == 2)
      N = 4;
  }
  __ESBMC_assert(n != 4, "the loop ran 4 times");
  return 0;
}
