/* The assumption holds only on the path that is never taken. */
int main(void)
{
  unsigned x = 1, y = 0;
  while (x != 0 || y > 9)
  {
    if (x > 100)
    {
      __ESBMC_assume(x > 100);
      x = x - 1;
    }
    else
      y = 0;
  }
  return 0;
}
