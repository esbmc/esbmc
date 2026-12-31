/* No claim fails, so none is skipped and the proof of each instance stands. */
int nondet_int(void);
int main(void)
{
  int a = nondet_int();
  __ESBMC_assume(a > 6);
  for (int i = 0; i < 3; i++)
  {
    __ESBMC_assert(a != i, "a is not i");
    if (i == 0)
      __ESBMC_assert(a != 6, "a is not 6");
  }
  return 0;
}
