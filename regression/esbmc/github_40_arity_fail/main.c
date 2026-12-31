// #40: calling a two-parameter function through a one-parameter pointer is
// undefined (C11 6.3.2.3p8); the missing argument was silently nondet.
int two(int a, int b)
{
  return a + b;
}

int main(void)
{
  int (*fp)(int) = (int (*)(int))two;
  return fp(1);
}
