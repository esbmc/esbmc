int nondet_int(void);

int main(void)
{
  int i = 0;
  while (i < 10 && nondet_int())
    i++;
  __ESBMC_assert(i <= 10, "bound");
  return 0;
}
