// #40: the pointer holds either a matching or a wrong-arity function. The
// wrong-arity target was dropped from the call, so its path was lost.
int nondet_int(void);

int one(int a)
{
  return a;
}

int two(int a, int b)
{
  return a + b;
}

int main(void)
{
  int (*fp)(int) = nondet_int() ? one : (int (*)(int))two;
  return fp(1);
}
