int main()
{
  int m = -4;
  unsigned short u = 7;
  u %= m;
  __ESBMC_assert(u == 3, "remainder");
  u = 40000;
  u /= m;
  __ESBMC_assert(u == 55536, "quotient");

  struct
  {
    unsigned f : 12;
  } s = {7};
  s.f %= m;
  __ESBMC_assert(s.f == 3, "bit-field");

  // An unsigned int is not promoted.
  unsigned v = 7;
  v %= m;
  __ESBMC_assert(v == 7, "unsigned int");
  return 0;
}
