_Bool nondet_bool();

int main()
{
  _Bool b = nondet_bool();
  b >>= 1;
  __ESBMC_assert(b, "still set");
  return 0;
}
