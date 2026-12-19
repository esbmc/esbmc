/* #12419: branches after consistent assumes are explored. */
int nondet_int(void);
int main(void)
{
  int a = nondet_int();
  __ESBMC_assume(a > 5);
  __ESBMC_assume(a < 30);
  int s = 0;
  for (int i = 0; i < 20; i++)
  {
    if (nondet_int() > 0)
      s++;
    __ESBMC_assert(s < 5, "bounded");
  }
  return 0;
}
