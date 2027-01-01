#define TOP ((__int128)1 << 70)
#define UTOP ((unsigned __int128)1 << 70)

unsigned __int128 nondet_u128(void);
__int128 nondet_i128(void);

int main(void)
{
  unsigned __int128 x = nondet_u128();
  unsigned __int128 m = nondet_u128();
  unsigned __int128 one = nondet_u128();
  __ESBMC_assume(x == UTOP);
  __ESBMC_assume(m == UTOP + 1);
  __ESBMC_assume(one == 1);
  __ESBMC_assert((x & m) == UTOP, "unsigned and");
  __ESBMC_assert((x | one) == UTOP + 1, "unsigned or");
  __ESBMC_assert((x ^ one) == UTOP + 1, "unsigned xor");

  __int128 s = nondet_i128();
  __int128 t = nondet_i128();
  __int128 u = nondet_i128();
  __ESBMC_assume(s == -TOP);
  __ESBMC_assume(t == -1);
  __ESBMC_assume(u == 1);
  __ESBMC_assert((s & t) == -TOP, "signed and");
  __ESBMC_assert((s | u) == 1 - TOP, "signed or");
  __ESBMC_assert((s ^ t) == TOP - 1, "signed xor");
  return 0;
}
