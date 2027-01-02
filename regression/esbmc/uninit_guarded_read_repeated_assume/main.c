int nondet_int(void);

int main(void)
{
  int n = nondet_int();
  int q = n;
  int x;
  if (n)
    x = 1;

  return (n != 0 && 10 / n == 1 && x) + (q && 10 / n == 1 && x);
}
