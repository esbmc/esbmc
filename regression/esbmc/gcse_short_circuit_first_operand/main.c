int nondet_int(void);
int main(void)
{
  int v = 1;
  int *p = nondet_int() ? &v : 0;
  _Bool a = p != 0 && *p + 1 == 2;
  _Bool b = p != 0 && *p + 1 == 2;
  __ESBMC_assert(a == b, "only p != 0 is shared");
  _Bool c = p == 0 || *p + 1 == 2;
  _Bool d = p == 0 || *p + 1 == 2;
  __ESBMC_assert(c == d, "only p == 0 is shared");
  return 0;
}
