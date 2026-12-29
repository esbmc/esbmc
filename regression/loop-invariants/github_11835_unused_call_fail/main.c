/* #11835: without a loop-invariant mode the invariant is not read, so the
 * call in it must not run before the loop on the uninitialised idx. */
#define MAX 5

int inc(int num)
{
  int res = 0;
  for (int i = 0; i < num; ++i)
    ++res;
  return res;
}

int main()
{
  int idx;
  int delta = 0;

  __ESBMC_loop_invariant(0 <= idx && idx <= MAX);
  __ESBMC_loop_invariant(delta == inc(idx));
  for (idx = 0; idx < MAX; ++idx)
    ++delta;
  __ESBMC_assert(delta == MAX - 1, "end");
}
