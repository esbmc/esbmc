/* #14639: a claim the abstraction violates at every k is reported once and
   leaves the other claims their proof. */
int main(void)
{
  int i = 0, j = 0, s = 0;
  __ESBMC_loop_invariant(i >= 0);
  while (i < 3)
  {
    s++;
    i++;
  }
  while (j < 3)
    j++;
  __ESBMC_assert(s == 3, "s is 3");
  __ESBMC_assert(j == 3, "j is 3");
  return 0;
}
