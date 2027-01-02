int nondet_int(void);

int main(void)
{
  int v = 1;
  int q = nondet_int();
  int *p = q ? &v : 0;
  int x;
  if (p)
    x = 1;

  int r = (p && *p == 1 && x) + (q && *p == 1 && x);
  __ESBMC_assert(q, "q is zero");
  return r;
}
