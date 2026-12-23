/* Results of a type narrower than 32 bits are reduced modulo 2^width. */
unsigned char nondet_uchar(void);
short nondet_short(void);
typedef unsigned char uchar4 __attribute__((vector_size(4)));
int main()
{
  unsigned char a = nondet_uchar();
  __ESBMC_assume(a >= 200);
  unsigned char inc = a, neg = -a, not= ~a, shl = a << 1;
  inc += 60;
  __ESBMC_assert(inc == a - 196, "addition");
  __ESBMC_assert(neg == 256 - a, "negation");
  __ESBMC_assert(not== 255 - a, "complement");
  __ESBMC_assert(shl == 2 * a - 256, "shift");
  short s = nondet_short();
  __ESBMC_assume(s == 300);
  s *= s;
  __ESBMC_assert(s == 24464, "multiplication");
  unsigned _BitInt(8) b = nondet_uchar(), c = nondet_uchar();
  __ESBMC_assume(b == 200 && c == 201);
  __ESBMC_assert(b + b == 144, "narrow addition");
  __ESBMC_assert(b - c == 255, "narrow subtraction");
  __ESBMC_assert(b * c == 8, "narrow multiplication");
  __ESBMC_assert(-b == 56, "narrow negation");
  __ESBMC_assert(~b == 55, "narrow complement");
  uchar4 v = {a, a, a, a}, w = v << 1;
  __ESBMC_assert(w[1] == 2 * a - 256, "narrow shift");
  _BitInt(8) d = b - 72, e = b - c;
  __ESBMC_assert(d / e == d, "narrow division");
  unsigned char k = 255;
  if (b == 200)
    k = k + 1;
  __ESBMC_assert(k == 0, "constant");
}
