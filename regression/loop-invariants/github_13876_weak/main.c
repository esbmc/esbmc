// The invariant leaves p unconstrained, so the write stays unproved.
int main(void)
{
  int a = 0, b = 0, i = 0;
  int *p = &a;
  __ESBMC_loop_invariant(0 <= i && i <= 3 && a >= 0);
  while (i < 3)
  {
    *p = 7;
    p = &b;
    i++;
  }
  __ESBMC_assert(i == 3, "end");
}
