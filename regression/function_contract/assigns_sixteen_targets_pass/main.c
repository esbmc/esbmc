/* One __ESBMC_assigns used to take at most six targets. With seven, the macro
 * pasted the seventh target into __ESBMC_assigns_g7, a call to an undeclared
 * function, so --enforce-contract said the function declares no contract
 * clauses. */
int g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16;

void set_all(void)
{
  __ESBMC_assigns(
    g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16);
  g1 = g2 = g3 = g4 = g5 = g6 = g7 = g8 = 1;
  g9 = g10 = g11 = g12 = g13 = g14 = g15 = g16 = 1;
}

int main(void)
{
  set_all();
  return 0;
}
