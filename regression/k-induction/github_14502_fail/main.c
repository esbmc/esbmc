_Bool nondet_bool(void);
int main(void)
{
  int x = 0;
  while (nondet_bool())
  {
    __ESBMC_assert(x != 3, "x is not 3");
    x++;
  }
  return 0;
}
