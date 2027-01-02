/* GitHub #13310: the loop computes the pointer in integers. */
int main()
{
  int a[2] = {0}, b[2] = {0};
  int *p = a;
  int i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    p = (int *)((unsigned long)b + 4);
    *p = 5;
    i++;
  }
  __ESBMC_assert(b[1] == 0, "b");
}
