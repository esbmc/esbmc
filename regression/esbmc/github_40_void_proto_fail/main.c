// #40: a prototyped `int (*)(void)` takes no argument, unlike an unprototyped
// `int (*)()`, so calling a two-parameter function through it is undefined.
int two(int a, int b)
{
  return a + b;
}

int main(void)
{
  int (*fp)(void) = (int (*)(void))two;
  return fp();
}
