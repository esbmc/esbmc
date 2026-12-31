/* "a is not i" holds at i == 0 but not at i == 1, which is not checked once
   "a is not 6" fails. */
int nondet_int(void);
int main(void)
{
  int a = nondet_int();
  __ESBMC_assume(a > 0);
  for (int i = 0; i < 3; i++)
  {
    __ESBMC_assert(a != i, "a is not i");
    if (i == 0)
      __ESBMC_assert(a != 6, "a is not 6");
  }
  return 0;
}
