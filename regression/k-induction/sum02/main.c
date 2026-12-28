/* The assertion is false: at n = 65536, n * (n + 1) wraps, and the right side
   is 32768 while sn is 2147516416. Finding that needs 65537 iterations, so
   the test stays KNOWNBUG; a SUCCESSFUL here would be unsound. */
unsigned int nondet_uint();

int main()
{
  unsigned int i, n = nondet_uint(), sn = 0;
  for (i = 0; i <= n; i++)
    sn = sn + i;

  assert(sn == (n * (n + 1)) / 2 || sn == 0);
}
