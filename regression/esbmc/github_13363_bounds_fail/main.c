int nondet_int(void);

int main(void)
{
  int a[2] = {0, 0};
  int i = nondet_int();
  return a[i];
}
