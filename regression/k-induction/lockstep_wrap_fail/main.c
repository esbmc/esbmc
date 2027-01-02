// The relation does not survive the wrap once the widths differ.
int nondet_int(void);

int main(void)
{
  unsigned x = 4294967290u, y = 4294967284u;
  while (nondet_int())
  {
    x += 1;
    y += 2;
  }
  __ESBMC_assert(y == 2ull * x - 4294967296ull, "twice, unwrapped");
  return 0;
}
