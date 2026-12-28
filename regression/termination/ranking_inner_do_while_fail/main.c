// The do-while ends with n == 1, so x is never decremented.
int main(void)
{
  int x = 1, y = 5, n;
  while (x > 0)
  {
    y = 5;
    n = 0;
    do
    {
      if (n > 0)
        y = y;
      n = n + 1;
    } while (n < 1);
    if (n <= 0)
      x--;
  }
  return 0;
}
