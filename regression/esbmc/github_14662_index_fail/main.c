int nondet_int(void);

int main(void)
{
  int a[2];
  int x = nondet_int();
  int y = nondet_int();
  a[x / y] = 1;
  return a[x / y];
}
