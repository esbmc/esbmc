void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
static void one(int a)
{
  reach_error();
}
static void two(int a, int b)
{
}
void (*good)(int, int) = two;
int main(void)
{
  void (*q)(int) = one;
  void (*p)(int, int) = (void (*)(int, int))q;
  p(1, 2);
  return 0;
}
