int nondet_int(void);

int main(void)
{
  int a[10];
  a[0] = 1;
  int x = nondet_int();
  if (x != 0 && x != 100)
    return 0;
  return a[(10 / x) & 3];
}
