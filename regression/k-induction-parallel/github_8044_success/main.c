unsigned nondet_uint(void);

int main(void)
{
  unsigned x = nondet_uint();
  __ESBMC_assert(x % 2 <= 1, "a remainder of 2 is 0 or 1");
  return 0;
}
