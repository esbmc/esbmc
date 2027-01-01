_Bool nondet_bool(void);

/* x is 2 in every fourth iteration. Assuming the violated claim as an induction
   hypothesis contradicts itself from k = 5 on and hides the bug at n = 9. */
int main(void)
{
  unsigned x = 0, n = 0;
  while (nondet_bool())
  {
    x = (x + 1) % 4;
    n++;
    __ESBMC_assert(x != 2, "x is not 2");
    __ESBMC_assert(n != 9, "n is not 9");
  }
  return 0;
}
