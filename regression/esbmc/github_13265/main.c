/* esbmc/esbmc#13265: the first iteration reaches the assertion, and i = 6
   violates it beyond the last k. */
_Bool nondet_bool(void);

int main(void)
{
  int i = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(i != 6, "i is not 6");
    i++;
  }
  return 0;
}
