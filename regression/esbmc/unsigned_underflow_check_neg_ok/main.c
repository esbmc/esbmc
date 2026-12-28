/* Negating zero does not wrap below zero. */
unsigned nondet_uint();
int main(void)
{
  unsigned a = nondet_uint();
  __ESBMC_assume(a == 0);
  unsigned c = -a;
  return (int)c;
}
