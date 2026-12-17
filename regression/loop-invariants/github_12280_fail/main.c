/* Counterpart of github_12280: the call conjunct does not hold on entry. */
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

  __ESBMC_loop_invariant(in_lele(1, idx, SIZE));
  __ESBMC_loop_invariant(!found || (vec[idx] == 99));
  while (!found && idx < SIZE)
  {
    found = vec[idx] == 99;
    if (!found)
      ++idx;
  }
  return 0;
}
