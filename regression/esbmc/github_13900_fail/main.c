static int g;

void f(void)
{
  __ESBMC_assert(g == 0, "g is 0");
}

int main(void)
{
  void (*p)(void) = f;
  f();
  g = 1;
  p();
  return 0;
}
