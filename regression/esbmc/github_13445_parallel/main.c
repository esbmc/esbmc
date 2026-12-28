extern unsigned __VERIFIER_nondet_uint(void);
int main(void)
{
  unsigned n = __VERIFIER_nondet_uint();
  if (n > 1000)
    n = 1000;
  unsigned x = 0;
  while (x < n)
    x++;
  __ESBMC_assert(x <= 1000, "x stays within the bound");
  return 0;
}
