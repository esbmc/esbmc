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
  // Neither test passes the pointer on, so the call still cannot enter one.
  void (*q)(int) = one;
  if (q && q != (void *)0)
    good(1, 2);
  return 0;
}
