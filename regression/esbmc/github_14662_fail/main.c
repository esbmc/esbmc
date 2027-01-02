int nondet_int(void);

int main(void)
{
  int a[2];
  a[0] = 1;
  a[1] = 2;
  int i = nondet_int();
  if (i >= 0 && i <= 2 && a[i] == 2)
    return 1;
  return 0;
}
