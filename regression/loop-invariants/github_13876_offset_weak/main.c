// The invariant allows one past a, which the loop writes: the offset the havoc
// leaves in p must not be taken for that of &a.
int main(void)
{
  int a = 0, b = 0, i = 0;
  int *p = &a;
  __ESBMC_loop_invariant(0 <= i && i <= 3 && (p == &a || p == &a + 1));
  while (i < 3)
  {
    *p = 7;
    p = &b;
    p = &a + 1;
    i++;
  }
}
