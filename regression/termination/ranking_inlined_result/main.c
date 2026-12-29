extern int __VERIFIER_nondet_int(void);

int one(void)
{
  return 1;
}

int main(void)
{
  int x = __VERIFIER_nondet_int(), r = 0;
  while (x > 0)
  {
    r = one();
    if (r > 0)
      x--;
  }
  return 0;
}
