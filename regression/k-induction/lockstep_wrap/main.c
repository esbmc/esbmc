// y wraps twice as often as x, and the relation holds modulo 2^32.
int nondet_int(void);

int main(void)
{
  unsigned x = 4294967290u, y = 4294967284u;
  while (nondet_int())
  {
    x += 1;
    y += 2;
  }
  __ESBMC_assert(y == 2 * x, "twice");
  return 0;
}
