// #1031: a loop bound held in a local assigned once is unrolled like a
// constant: with no loop left, k=1 proves the claim.
int main()
{
  int N = 10;
  int s = 0;
  for (int i = 0; i < N; i++)
    s += 2;
  __ESBMC_assert(s == 20, "the loop ran N times");
  return 0;
}
