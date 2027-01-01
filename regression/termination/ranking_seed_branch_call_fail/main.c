// x is not always 0 at the loop: the call sets it to -5.
extern int __VERIFIER_nondet_int(void);

int x;

void f(void)
{
  x = -5;
}

int main(void)
{
  int c = __VERIFIER_nondet_int();
  x = 0;
  if (c)
    f();
  while (x < 10)
    if (x >= 0)
      x++;
  return 0;
}
