int vec[4];

int main()
{
  __ESBMC_assume(vec[0] == vec[1]);
  __ESBMC_assert(1, "true 1");
  __ESBMC_assume(vec[1] != vec[2]);
  __ESBMC_assert(1, "true 2");
}
