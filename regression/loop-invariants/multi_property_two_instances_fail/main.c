/* The first call fails only against the weak invariant, which must not skip
   the second one, a real violation (esbmc/esbmc#14639). */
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
    __ESBMC_loop_invariant(i >= 0);
    while (i < 3)
    {
      s++;
      i++;
    }
    check(s);
  }
  else
    check(4);
  return 0;
}
