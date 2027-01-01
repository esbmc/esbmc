unsigned long long nondet_ull(void);

int main(void)
{
  unsigned long long s = nondet_ull();
  if (s >= 1 && s <= 64)
    if (s < 64 && (16ull >> s) == 2)
      __ESBMC_assert(0, "reached with s == 3");
  return 0;
}
