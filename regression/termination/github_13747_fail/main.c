// x wraps to 0 in the second iteration, after which y stays at 8.
int main(void)
{
  unsigned x = 1;
  int y = 10;
  while (y > 0)
  {
    if (x != 0)
      y--;
    x = x * 65536u;
  }
  return 0;
}
