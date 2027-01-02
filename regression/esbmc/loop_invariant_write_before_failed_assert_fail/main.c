_Bool nondet_bool(void);

/* --multi-property runs on past a failed assertion, so the write before it
 * reaches the next iteration and must be havocked. */
int main(void)
{
  int x = 0, i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 10);
  while (i < 10)
  {
    if (nondet_bool())
    {
      x = 1;
      __ESBMC_assert(0, "stop");
    }
    ++i;
  }
  __ESBMC_assert(x == 0, "x is untouched");
  return 0;
}
