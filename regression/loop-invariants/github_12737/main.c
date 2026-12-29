// Issue #12737: the inner call must be re-evaluated along with the outer one.
int copy(int num)
{
  return num;
}

int main()
{
  int idx = 0;
  int a, b;

  __ESBMC_assume(0 <= a && a < 5);
  __ESBMC_assume(a == b);

  __ESBMC_loop_invariant(0 <= idx && idx <= 5);
  __ESBMC_loop_invariant(a == copy(copy(b)));
  while (idx < 5)
  {
    ++a;
    ++b;
    ++idx;
  }
  __ESBMC_assert(a == b, "end");
}
