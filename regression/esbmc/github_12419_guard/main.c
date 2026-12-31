/* #12419: branches after contradictory assumes are on a dead path and are
 * not explored. */
int nondet_int(void);
int main(void)
{
  int a = nondet_int();
  __ESBMC_assume(a > 5);
  __ESBMC_assume(a < 3);
  int s = 0;
  for (int i = 0; i < 20; i++)
  {
    if (nondet_int() > 0)
      s++;
    __ESBMC_assert(s >= 0 && s <= 20, "bounded");
  }
  return 0;
}
