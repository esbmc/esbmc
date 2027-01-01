__int128 nondet_i128(void);

int main(void)
{
  __int128 x = nondet_i128();
  __int128 m = nondet_i128();
  // The upper bound fits in uint64_t but not in int64_t
  __ESBMC_assume(x >= 1 && x <= ((__int128)1 << 63) + 5);
  __ESBMC_assume(m >= 1 && m <= ((__int128)1 << 63) + 5);
  __ESBMC_assert((x | m) <= 7, "at most 7");
  return 0;
}
