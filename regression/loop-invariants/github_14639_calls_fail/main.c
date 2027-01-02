/* #14639: the call past the annotated loop fails only against the abstraction,
   the other one in the program. */
void check(int v)
{
  __ESBMC_assert(v == 3, "v is 3");
}
_Bool nondet_bool(void);
int main(void)
{
  int i = 0, s = 0;
  if (nondet_bool())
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
