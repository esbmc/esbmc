/* g, called through p, calls f again before f has returned. */
void (*p)(void);
int x;

void h(void)
{
}

void f(void)
{
  if (x)
  {
    p();
    x = 5;
  }
}

void g(void)
{
  p = h;
  x = 1;
  f();
  __ESBMC_assert(x == 0, "f sets x to 5");
}

int main(void)
{
  p = g;
  x = 1;
  void (*q)(void) = f;
  q();
  return 0;
}
