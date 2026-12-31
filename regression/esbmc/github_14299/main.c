// The value of E1 op= E2 is that of E1 after it, in the type of E1
// (C11 6.5.16p3), not in the type the operation runs in.
int main()
{
  short s = 0;
  long long wide = (s -= 1u);
  __ESBMC_assert(wide == -1, "short");

  int i = 0;
  wide = (i -= 1u);
  __ESBMC_assert(wide == -1, "int");

  int j = 3;
  __ESBMC_assert((j *= 1.0) / 2 == 1.0, "integer division");

  unsigned char c = 255;
  wide = (c += 1);
  __ESBMC_assert(wide == 0, "unsigned char");

  struct
  {
    int f : 4;
  } b = {0};
  wide = (b.f -= 1u);
  __ESBMC_assert(wide == -1, "bit-field");

  _Atomic int a = 0;
  wide = (a -= 1u);
  __ESBMC_assert(wide == -1, "atomic");
  return 0;
}
