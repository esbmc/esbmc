// #40: calling a three-parameter function through a four-parameter pointer is
// undefined (C11 6.3.2.3p8); the extra argument was silently dropped.
int three(int a, int b, int c)
{
  return a + b + c;
}

int main(void)
{
  int (*fp)(int, int, int, int) = (int (*)(int, int, int, int))three;
  return fp(1, 2, 3, 4);
}
