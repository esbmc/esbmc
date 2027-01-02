/* A write after a failed assertion still belongs to the loop: --multi-property
   goes on past it (#11364). */
_Bool nondet_bool(void);
int main(void)
{
  unsigned x = 0, y = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(y == 0 || x < 15, "late");
    if (x == 3)
    {
      __ESBMC_assert(0, "reach");
      y = 1;
    }
    if (x < 20)
      x++;
  }
  return 0;
}
