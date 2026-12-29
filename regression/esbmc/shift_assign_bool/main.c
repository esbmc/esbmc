_Bool nondet_bool();

int main()
{
  _Bool b = nondet_bool();
  _Bool old = b;
  b >>= 0;
  __ESBMC_assert(b == old, "shift by 0");
  b >>= 1;
  __ESBMC_assert(b == 0, "shift by 1");
  _Bool c = 1;
  __ESBMC_assert((c >>= 1) == 0, "value of the assignment");
  return 0;
}
