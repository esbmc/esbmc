// Both paths may undo the progress of the other one.
extern int __VERIFIER_nondet_int(void);

int main(void)
{
  int x = 1, y = 0;
  while (x > 0 || y > 0)
  {
    if (y > 0)
    {
      y--;
      x = 1;
    }
    else
    {
      x--;
      y = 1;
    }
  }
  return 0;
}
