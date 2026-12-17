// Issue #12290: the call in the third invariant runs only when found holds.
#define SIZE 5
typedef char data_t;
typedef int idx_t;
_Bool check(idx_t idx, data_t vec[SIZE]) { return vec[idx] == 99; }
int main()
{
  data_t vec[SIZE];
  idx_t idx = 0;
  _Bool found = 0;
  __ESBMC_loop_invariant(0 <= idx && idx <= SIZE);
  __ESBMC_loop_invariant(!found || (idx < SIZE));
  __ESBMC_loop_invariant(!found || check(idx, vec));
  while (!found && idx < SIZE)
  {
    found = vec[idx] == 99;
    if (!found) ++idx;
  }
  __ESBMC_assert(!found || (vec[idx] == 99), "end");
}
