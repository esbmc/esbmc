// The inner loop moves the pointer that the outer one writes through.
int main(void)
{
  int a[20] = {0};
  int i = 0, j;
  int *p = a, *q;
  __ESBMC_loop_invariant(a[3] <= 1);
  while (i < 8)
  {
    q = p;
    j = 0;
    __ESBMC_loop_invariant(j >= 0 && j <= 1);
    while (j < 1)
    {
      q++;
      j++;
    }
    *q = 1;
    p++;
    i++;
  }
  __ESBMC_assert(a[3] <= 1, "a[3]");
}
