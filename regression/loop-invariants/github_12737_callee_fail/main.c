// Issue #12737: the call that yields the callee must be re-evaluated too. The
// invariant holds on entry only.
typedef int (*fn)(int);

int copy(int num)
{
  return num;
}

int one(int num)
{
  return 1;
}

fn pick(int i)
{
  return i == 0 ? copy : one;
}

int main()
{
  int idx = 0;

  __ESBMC_loop_invariant(pick(idx)(0) == 0);
  while (idx < 5)
    ++idx;
}
