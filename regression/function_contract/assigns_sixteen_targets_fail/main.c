/* Sixteen targets parse, and a write outside them is still reported. */
int g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16;

void set_all(void)
{
  __ESBMC_assigns(
    g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16);
  g1 = g2 = g3 = g4 = g5 = g6 = g7 = g8 = 1;
  g0 = 1;
  g9 = g10 = g11 = g12 = g13 = g14 = g15 = g16 = 1;
}

int main(void)
{
  set_all();
  return 0;
}
