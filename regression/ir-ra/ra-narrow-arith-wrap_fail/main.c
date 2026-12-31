/* The unreduced sum contradicted the range of c, so anything was proved. */
unsigned char nondet_uchar(void);
int main()
{
  unsigned char a = nondet_uchar(), b = nondet_uchar();
  __ESBMC_assume(a >= 200 && b >= 100);
  unsigned char c = a + b;
  __ESBMC_assert(c == 7, "vacuously true without the reduction");
}
