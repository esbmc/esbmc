/* Issue #12280: the bounds check of an indexed invariant conjunct must be
 * assumed under a conjunct that is a function call. */
#define SIZE 5

_Bool in_lele(int lo, int val, int hi)
{
  return (lo <= val) && (val <= hi);
}

int main(void)
{
  int vec[SIZE];
  int idx = 0;
  _Bool found = 0;

  __ESBMC_loop_invariant(in_lele(0, idx, SIZE));
  __ESBMC_loop_invariant(!found || (idx < SIZE));
  __ESBMC_loop_invariant(!found || (vec[idx] == 99));
  while (!found && idx < SIZE)
  {
    found = vec[idx] == 99;
    if (!found)
      ++idx;
  }
  __ESBMC_assert(!found || (vec[idx] == 99), "found implies 99");
  return 0;
}
