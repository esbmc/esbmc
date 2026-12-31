int main(void)
{
  int *p = __builtin_alloca(2 * sizeof(int)), s = 0;
  p[0] = 1;
  for (int i = 0; i < 2; i++)
    s += p[i];
  __ESBMC_assert(s < 5 || s > 6, "sum");
  return 0;
}
