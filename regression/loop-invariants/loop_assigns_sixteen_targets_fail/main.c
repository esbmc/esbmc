/* Sixteen loop targets parse, and a write outside them is still reported. */
int g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14;

int main(void)
{
  unsigned n, i = 0, s = 0;
  __ESBMC_assume(n < 50);
  __ESBMC_loop_invariant(i <= n && s == i);
  __ESBMC_loop_assigns(
    i, s, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14);
  while (i < n)
  {
    i++;
    s++;
    g0 = 1;
    g1 = g2 = g3 = g4 = g5 = g6 = g7 = g8 = 1;
    g9 = g10 = g11 = g12 = g13 = g14 = 1;
  }
  __ESBMC_assert(s == n, "s == n");
  return 0;
}
