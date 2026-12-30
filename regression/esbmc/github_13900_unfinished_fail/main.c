/* g, called through p, continues after its own call of f. */
void (*p)(void);
int y;

void h(void)
{
}

void k(void)
{
  __ESBMC_assert(y == 0, "y is 0");
}

void f(void)
{
  p();
}

void g(void)
{
  p = h;
  f();
  y = 1;
  k();
}

int main(void)
{
  void (*q)(void) = f;
  k();
  p = g;
  q();
  return 0;
}
