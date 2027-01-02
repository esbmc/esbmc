/* esbmc/esbmc#14759 with an invariant that decides "s is 3". */
int nondet_int(void);
int main(void)
{
  int i = 0, s = 0;
  int x = nondet_int();
  if (x == 5)
    return 0;
  __ESBMC_assert(x != 5, "x is not 5");
  __ESBMC_loop_invariant(i >= 0 && i <= 3 && s == i);
  while (i < 3)
  {
    s++;
    i++;
  }
  __ESBMC_assert(s == 3, "s is 3");
  return 0;
}
