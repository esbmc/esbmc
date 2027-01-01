__int128 nondet_i128(void);

int main(void)
{
  __int128 x = nondet_i128();
  __ESBMC_assume(x == -((__int128)1 << 100));
  __ESBMC_assert(
    x >> (__int128)1 == -((__int128)1 << 99), "negative 128-bit operand");
  return 0;
}
