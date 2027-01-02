_Bool nondet_bool(void);
int main(void)
{
  int i = 0, s = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3 && s == i);
  while (i < 3)
  {
    s++;
    i++;
  }
  if (nondet_bool())
    __ESBMC_assert(s == 3, "s is 3");
  return 0;
}
