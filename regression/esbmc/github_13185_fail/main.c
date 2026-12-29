unsigned _BitInt(7) nondet_b(void);
int main(void)
{
  unsigned _BitInt(7) n = nondet_b();
  __ESBMC_assert((int)(~(n << 1)) < 127, "seven bits");
}
