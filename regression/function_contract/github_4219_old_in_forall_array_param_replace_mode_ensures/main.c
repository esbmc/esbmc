// __ESBMC_old(r[j]) on a pointer parameter, quantified DIRECTLY IN ENSURES,
// under --replace-call-with-contract (#7057).
//
// materialize_old_snapshots_at_callsite copies the caller's region into an
// array before the havoc, with the extent from the callee's own
// __ESBMC_is_fresh(r, N) clause rebound to the caller's argument. The ensures
// must then index that array. The call-site snapshot used to lose its region
// mark, so replace_old_in_expr put the array where the old pointer was, and
// the SMT encoding rejected the pointer arithmetic on it ("Non-pointer op
// being interpreted as pointer without cast"). The assertion checks that the
// quantified ensures reaches the caller with the snapshotted values; see the
// _fail sibling for one it refutes. (The same reference only in a
// loop_invariant builds no snapshot at all; see
// github_4219_old_in_forall_array_param_replace_mode_loopinv_pass.)

#define N 4

void bump(int r[N])
{
  unsigned j;
  __ESBMC_requires(__ESBMC_is_fresh(r, N * sizeof(int)));
  __ESBMC_ensures(__ESBMC_forall(&j, !(j < N) || (r[j] == __ESBMC_old(r[j]) + 1)));
  __ESBMC_assigns(r);

  for (unsigned i = 0; i < N; i++)
    r[i] = r[i] + 1;
}

int main(void)
{
  int arr[N] = {1, 2, 3, 4};
  bump(arr);
  __ESBMC_assert(
    arr[0] == 2 && arr[3] == 5,
    "ensures propagated the incremented values to the caller");
  return 0;
}
