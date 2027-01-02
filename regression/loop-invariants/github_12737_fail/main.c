// Issue #12737: the invariant holds on entry only. Reading the inner call's
// pre-loop result proved the inductive step.
int copy(int num)
{
  return num;
}

int main()
{
  int idx = 0;

  __ESBMC_loop_invariant(copy(copy(idx)) == 0);
  while (idx < 5)
    ++idx;
}
