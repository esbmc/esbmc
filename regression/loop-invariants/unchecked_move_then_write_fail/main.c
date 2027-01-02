// The loop only moves p; the write that needs its target comes after.
int main(void)
{
  int a[20] = {0};
  int i = 0;
  int *p = a;
  __ESBMC_loop_invariant(i >= 0 && i <= 3);
  while (i < 3)
  {
    p++;
    i++;
  }
  *p = 1;
  __ESBMC_assert(a[3] == 0, "a[3]");
}
