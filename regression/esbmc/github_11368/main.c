int vec[4];

int main()
{
  __ESBMC_assume(vec[0] == vec[1]);
  __ESBMC_assert(1, "true 1");
  // vec is zero-initialised, so this assumes 0 != 0 and the rest is dead.
  __ESBMC_assume(vec[1] != vec[2]);
  __ESBMC_assert(1, "true 2");
}
