int main(void)
{
  _Bool unset[2];
  _Bool flags[4] = {1, 0, 1, 0};
  unsigned i;
  __ESBMC_assume(i < 4);

  flags[i] = !flags[i];
  __ESBMC_assert(!flags[1] || unset[1], "flag 1 stays clear");
  return 0;
}
