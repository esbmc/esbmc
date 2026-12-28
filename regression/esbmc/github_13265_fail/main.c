/* esbmc/esbmc#13265: k = 3 violates "i is not 2". The loop reaches the other
   assertion too, and i = 6 violates it beyond the last k. */
_Bool nondet_bool(void);

int main(void)
{
  int i = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(i != 2, "i is not 2");
    __ESBMC_assert(i != 6, "i is not 6");
    i++;
  }
  return 0;
}
