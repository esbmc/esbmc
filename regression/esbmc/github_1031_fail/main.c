// #1031: once the loop with a local bound is unrolled, k=1 reaches the
// wrong claim after it.
int main()
{
  int N = 10;
  int s = 0;
  for (int i = 0; i < N; i++)
    s += 2;
  __ESBMC_assert(s == 18, "the loop ran N - 1 times");
  return 0;
}
