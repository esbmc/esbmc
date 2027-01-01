// Two assertions of one line that read alike keep a row each.
#define BOTH(a, b)                                                             \
  __ESBMC_assert(a, "in range");                                               \
  __ESBMC_assert(b, "in range")

int main(void)
{
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3);
  while (i < 3)
  {
    BOTH(i < 3, i < 2);
    i++;
  }
  return 0;
}
