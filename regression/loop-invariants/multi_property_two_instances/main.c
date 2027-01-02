/* esbmc/esbmc#14639 with an invariant that decides both calls. */
void check(int v)
{
  __ESBMC_assert(v == 3, "v is 3");
}

int nondet_int(void);

int main(void)
{
  int i = 0, s = 0;
  if (nondet_int())
  {
    __ESBMC_loop_invariant(i >= 0 && i <= 3 && s == i);
    while (i < 3)
    {
      s++;
      i++;
    }
    check(s);
  }
  else
    check(3);
  return 0;
}
