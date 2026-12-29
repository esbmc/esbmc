/* A cast to a type narrower than 32 bits reduces the value modulo 2^width. */
int nondet_int(void);
int main()
{
  int x = nondet_int();
  __ESBMC_assume(x >= 300 && x <= 310);
  __ESBMC_assert((unsigned char)x == x - 256, "unsigned char");
  __ESBMC_assert((signed char)(x - 150) == x - 406, "signed char");
  __ESBMC_assert((short)(x + 40000) == x - 25536, "short");
  __ESBMC_assert((unsigned char)-x == 512 - x, "negative to unsigned char");
}
