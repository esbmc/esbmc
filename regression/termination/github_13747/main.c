int main(void)
{
  unsigned x = 1;
  int y = 10;
  while (y > 0)
  {
    if (x != 0)
      y--;
    x = 2u - x;
  }
  return 0;
}
