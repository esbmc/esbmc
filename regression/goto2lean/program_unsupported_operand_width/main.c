int main(void)
{
  unsigned _BitInt(7) v = 1;
  int r = (int)(~(v << 1));
  __ESBMC_assert(r == -3, "wraps at 7 bits");
}
