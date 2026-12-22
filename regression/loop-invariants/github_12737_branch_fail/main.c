// Issue #12737: the ternary ahead of add() must not keep add(), which runs
// unconditionally, from being re-evaluated. idx breaks the invariant.
int copy(int num)
{
  return num;
}

int add(int x, int y)
{
  return x + y;
}

int main()
{
  int idx = 0, k = 0;

  __ESBMC_loop_invariant((k == 0 ? copy(k) : 3) == 0 && add(k, idx) == 0);
  while (idx < 5)
    ++idx;
}
