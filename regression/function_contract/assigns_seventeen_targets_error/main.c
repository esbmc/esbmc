/* Past sixteen targets the macro names its limit. */
int g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, g17;

void set_all(void)
{
  __ESBMC_assigns(
    g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16, g17);
  g1 = 1;
}

int main(void)
{
  set_all();
  return 0;
}
