/* a - b below INT_MIN: negative a minus positive b. */
int nondet_int();
int main(void)
{
  int a = nondet_int(), b = nondet_int();
  __ESBMC_assume(b > 0);
  int c = a - b;
  return c;
}
