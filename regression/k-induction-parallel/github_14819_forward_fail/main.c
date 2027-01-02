int nondet_int(void);

int main(void)
{
  int n = nondet_int() & 3, s = 0;
  for (int i = 0; i < n; i++)
    s += i;
  __ESBMC_assert(s != 3, "s is not 3");
  return 0;
}
