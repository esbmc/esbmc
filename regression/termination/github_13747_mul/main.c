int main(void)
{
  unsigned x = 1;
  int y = 10;
  while (y > 0)
  {
    if (x != 0)
      y--;
    x = x * 3u; /* odd forever */
  }
  return 0;
}
