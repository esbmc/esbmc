void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
static double one(int a)
{
  reach_error();
  return 0;
}
static int two(int a)
{
  return 1;
}
int (*good)(int) = two;
int main(void)
{
  double (*q)(int) = one;
  int (*p)(int) = (int (*)(int))q;
  p(1);
  return 0;
}
