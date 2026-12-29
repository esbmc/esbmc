// #40: the wrong-arity function is in the pointer's value set, but the call
// is only reached when the pointer holds the matching one, so no claim fails.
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
  int c = nondet_int();
  int (*fp)(int) = c ? one : (int (*)(int))two;
  if (c)
    return fp(1);
  return 0;
}
