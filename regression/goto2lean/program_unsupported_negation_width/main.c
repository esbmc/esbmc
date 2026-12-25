int main(void)
{
  _BitInt(7) v = 1;
  int r = (int)(-(v << 1));
  __ESBMC_assert(r == -2, "two");
}
