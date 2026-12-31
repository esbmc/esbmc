// #12188: 0 times a negative constant is 0. Its interval was a "negative zero"
// outside [0, 0], so interval arithmetic took x * -1 != 0 to always hold.
int main()
{
  long long x = 0;
  if (x * -1LL != 0)
    __ESBMC_assert(0, "x * -1 is 0");
  return 0;
}
