unsigned __int128 nondet_u128(void);

int main(void)
{
  unsigned __int128 x = nondet_u128();
  unsigned __int128 m = nondet_u128();
  __ESBMC_assume(x >= 1 && x <= ((unsigned __int128)1 << 70) + 5);
  __ESBMC_assume(m >= 1 && m <= ((unsigned __int128)1 << 70) + 5);
  __ESBMC_assert((x & m) <= 7, "at most 7");
  return 0;
}
