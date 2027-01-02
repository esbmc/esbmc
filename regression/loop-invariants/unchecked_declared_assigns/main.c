// Symex drops a write through a pointer that the havoc left without a target,
// and no claim reports it here, so the invariant must not be used.
int main(void)
{
  int a[20] = {0};
  int i = 0;
  int *p = a;
  __ESBMC_loop_assigns(i, p, a);
  __ESBMC_loop_invariant(a[3] <= 1);
  while (i < 8)
  {
    *p = 1;
    p++;
    i++;
  }
  __ESBMC_assert(a[3] <= 1, "a[3]");
}
