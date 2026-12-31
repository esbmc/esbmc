// The first loop leaves x at -3, so the second never changes it.
int main(void)
{
  int x = 0, i = 0;
  int *p = &x;
  while (i < 3)
  {
    *p = *p - 1;
    i++;
  }
  while (x < 10)
    if (x >= 0)
      x++;
  return 0;
}
