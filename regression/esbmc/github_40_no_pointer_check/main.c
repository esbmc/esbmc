// #40: the incompatible-type claim on a function-pointer call is a pointer
// check, so --no-pointer-check (as the SV-COMP unreach-call setup passes)
// turns it off.
int two(int a, int b)
{
  return a + b;
}

int main(void)
{
  int (*fp)(int) = (int (*)(int))two;
  return fp(1);
}
