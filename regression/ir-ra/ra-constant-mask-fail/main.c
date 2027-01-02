int main()
{
  long x;
  __ESBMC_assert((x | 1) >= x, "setting a bit does not decrease");
  __ESBMC_assert((x & 0xF0) != 0x30, "middle bits");
  return 0;
}
