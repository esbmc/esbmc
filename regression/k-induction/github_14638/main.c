/* esbmc/esbmc#14638: the second assertion needs the first as a hypothesis, and
   the inductive step proves both at once. */
_Bool nondet_bool(void);

int main(void)
{
  int i = 0, j = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(i == 0, "i stays 0");
    j = i;
  }
  __ESBMC_assert(j == 0, "j stays 0");
  return 0;
}
