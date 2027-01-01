unsigned __int128 nondet_u128(void);

int main(void)
{
  unsigned __int128 x = nondet_u128();
  if (x == (unsigned __int128)1 << 64)
    if (x >> (unsigned __int128)1 == (unsigned __int128)1 << 63)
      __ESBMC_assert(0, "the bound does not fit in 64 bits");

  // The bounds of s | t are cut to 64 bits, which gives an empty count range
  unsigned __int128 s = nondet_u128(), t = nondet_u128();
  __ESBMC_assume(s >= 0xffffffffffffffffull);
  __ESBMC_assume(s <= (unsigned __int128)0xffffffffffffffffull + 4);
  __ESBMC_assume(t >= 1 && t <= 2);
  __ESBMC_assume(x >= 1 && x <= 2);
  unsigned __int128 k = s | t;
  unsigned __int128 r = x << k;
  return 0;
}
