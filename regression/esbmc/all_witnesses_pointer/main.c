int main(void)
{
  int x, y;
  int *p;
  __ESBMC_assume(p != &x && p != &y);
  __ESBMC_assert(p != &x && p != &y, "pointer");
  return 0;
}
