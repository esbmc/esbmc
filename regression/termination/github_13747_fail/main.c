int main(void)
{
  unsigned x = 1;
  int y = 10;
  while (y > 0)
  {
    if (x != 0)
      y--;
    x = x * 65536u; /* 0 after two iterations */
  }
  return 0;
}
