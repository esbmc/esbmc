// #40: a float returned through an int-returning pointer is read in the wrong
// format, so the call is undefined.
float half(int a)
{
  return a / 2.0f;
}

int main(void)
{
  int (*fp)(int) = (int (*)(int))half;
  return fp(1);
}
