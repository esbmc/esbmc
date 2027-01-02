extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = 0;
  if (__VERIFIER_nondet_int())
  {
    x = -5;
    goto inside;
  }
  x = 0;
  while (x < 10)
  {
  inside:
    if (x >= 0)
      x++;
  }
  return 0;
}
