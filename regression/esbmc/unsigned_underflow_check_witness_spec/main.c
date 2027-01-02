/* Unsigned wraparound is not SV-COMP's signed overflow property, so the
 * witness keeps the error-call specification. */
unsigned nondet_uint();
int main(void)
{
  unsigned a = nondet_uint(), b = nondet_uint();
  __ESBMC_assume(a < b);
  unsigned c = a - b;
  return (int)c;
}
