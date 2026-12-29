int nondet_int(void);

/* (x, y) decreases lexicographically; no weighted sum does, since y may be
 * set to anything when x drops. */
int main(void)
{
  int x = nondet_int(), y = nondet_int(), z;
  while (x > 0 || y > 0)
  {
    if (y > 0)
      y--;
    else
    {
      x--;
      z = x & 0xffff;
      y = z;
    }
  }
  return 0;
}
