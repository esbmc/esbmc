/* Issue #12418 */
int nondet_int(void);

int main(void)
{
  int a = nondet_int();
  __ESBMC_assume(a > 0 && a < 10);
  __ESBMC_assert(a + 1 > 1, "provable one");
  __ESBMC_assert(a > 5, "fails");
  __ESBMC_assert(a < 20, "provable two");
  return 0;
}
