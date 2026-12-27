// No sum of x and y with weights of -1, 0 or 1 decreases on both paths.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = __VERIFIER_nondet_int(), y = __VERIFIER_nondet_int();
  if (x < 0 || x > 1000 || y < 0 || y > 1000)
    return 0;
  while (x > 0 || y > 2)
  {
    if (x > 0)
    {
      x--;
      y += 2;
    }
    else
    {
      y -= 3;
      x++;
    }
  }
  return 0;
}
