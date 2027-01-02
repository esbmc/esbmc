extern int nondet_int(void);
int main()
{
  int i = 0, y = 0, x = 0;
  if (nondet_int())
  {
    y = 1;
    goto mid;
  }
  __ESBMC_loop_invariant(i >= 0 && i <= 10 && x == 0);
  while (i < 10)
  {
    i = i + 1;
  mid:
    if (y == 1)
      x = 1;
  }
  __ESBMC_assert(x == 0 || y == 1, "x set only via the jump");
  return 0;
}
