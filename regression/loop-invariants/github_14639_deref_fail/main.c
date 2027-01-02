/* #14639: as github_14639_shared_fail, for a bounds check, which the copy of
   the loop body and the loop report as one claim. */
int main(void)
{
  int a[3], i = 0;
  int *p = a;
  __ESBMC_loop_invariant(i >= 0);
  while (i < 4)
  {
    p[i] = 1;
    i++;
  }
  return 0;
}
