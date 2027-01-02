/* #14639: --loop-invariant checks the invariant on a copy of the loop body. The
   copy and the loop share the assertion in check(), which only the copy
   violates at k = 1. */
void check(int v)
{
  __ESBMC_assert(v != 2, "v is not 2");
}
int main(void)
{
  int i = 0;
  __ESBMC_loop_invariant(i >= 0);
  while (i < 4)
  {
    check(i);
    i++;
  }
  return 0;
}
