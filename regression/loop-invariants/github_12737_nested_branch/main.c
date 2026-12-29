// Issue #12737: add() runs in one branch of the outer ternary only.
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
  int idx = 0;
  _Bool p, c;

  __ESBMC_loop_invariant(0 <= idx && idx <= 5);
  __ESBMC_loop_invariant(
    (p ? add(c ? copy(0) : 3, copy(copy(1))) : 0) == (p ? (c ? 1 : 4) : 0));
  while (idx < 5)
    ++idx;
  __ESBMC_assert(idx == 5, "end");
}
