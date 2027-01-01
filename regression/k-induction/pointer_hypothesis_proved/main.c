_Bool nondet_bool(void);

int main(void)
{
  int a[10];
  int *p = a;
  while (nondet_bool() && p >= a && p < a + 10)
  {
    __ESBMC_assert(p <= a + 9, "p stays in the array");
    *p = 0;
    p = p + 1;
  }
  return 0;
}
