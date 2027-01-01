unsigned nondet_uint(void);

int main(void)
{
  unsigned x = nondet_uint();
  if (x == 0x80000000u)
    if ((x << 1u) == 0)
      __ESBMC_assert(0, "always reached for this x");
  return 0;
}
