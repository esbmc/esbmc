// p is never reassigned and t belongs to one iteration, so every write keeps its
// target and the invariant is used.
int main(void)
{
  int a[200] = {0};
  int i = 0;
  int *p = a;
  __ESBMC_loop_invariant(i >= 0 && i <= 100 && (i <= 3 || a[3] == 1));
  while (i < 100)
  {
    int *t = p + i;
    *t = 1;
    i++;
  }
  __ESBMC_assert((i <= 3 || a[3] == 1), "a[3]");
}
