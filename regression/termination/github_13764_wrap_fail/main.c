/* x + y decreases in unbounded arithmetic, but y wraps from 0 to UINT_MAX. */
int main(void)
{
  unsigned x = 1, y = 1;
  while (x > 0 || y != 5000000)
  {
    if (x > 0)
      x--;
    else
    {
      y--;
      x = y & 0;
      if (y == 0)
        y = 1;
    }
  }
  return 0;
}
