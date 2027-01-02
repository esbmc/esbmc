/* The unreduced value contradicted the range of c, so anything was proved. */
int nondet_int(void);
short nondet_short(void);
unsigned char nondet_uchar(void);
int main()
{
  int x = nondet_int();
  __ESBMC_assume(x >= 300 && x <= 310);
  unsigned char c = x;
  __ESBMC_assert(c == 7, "symbolic value");
  /* The simplifier folds these to constants outside unsigned char. */
  unsigned char k = (unsigned char)300.5;
  if (x == 300)
    k = (unsigned char)301.5;
  __ESBMC_assert(k == 7, "constant value");
  short h = nondet_short();
  unsigned char high = nondet_uchar();
  __ESBMC_assume(h >= 0 && high >= 200);
  ((unsigned char *)&h)[1] = high;
  __ESBMC_assert(h == 7, "byte written");
}
