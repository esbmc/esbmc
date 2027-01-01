/* The assertion follows only from the write staying in bounds, which the
   inductive step cannot prove. */
_Bool nondet_bool(void);

int main(void)
{
  int a[10];
  int *p = a;
  while (nondet_bool())
  {
    __ESBMC_assert(p <= a + 10, "p stays in the array");
    *p = 0;
    p = p + 1;
  }
  return 0;
}
