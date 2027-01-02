int main(void)
{
  _Bool flags[4] = {1, 0, 1, 0};
  unsigned i;
  __ESBMC_assume(i < 4);

  _Bool old = flags[i];
  flags[i] = !old;
  __ESBMC_assert(flags[i] != old, "the element is flipped");
  return 0;
}
