/* The write through d resets x in every iteration. */
int main(void)
{
  unsigned x = 8, y = 0, *d = &x;
  while (x > 0 || y > 9)
  {
    x = x / 2;
    y = 0;
    *d = 8;
  }
  return 0;
}
