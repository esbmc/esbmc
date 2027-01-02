/* esbmc/esbmc#14759: most models violate only "s is 3", against the weak
   invariant. The loop does not affect "x is not 5", which the program itself
   violates. */
int nondet_int(void);
int main(void)
{
  int i = 0, s = 0;
  int x = nondet_int();
  __ESBMC_assert(x != 5, "x is not 5");
  __ESBMC_loop_invariant(i >= 0);
  while (i < 3)
  {
    s++;
    i++;
  }
  __ESBMC_assert(s == 3, "s is 3");
  return 0;
}
