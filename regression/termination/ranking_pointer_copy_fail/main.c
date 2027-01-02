// q keeps pointing to x when p moves on.
int main(void)
{
  int x = 1, y = 0;
  int *p = &x;
  int *q = p;
  p = &y;
  while (x > 0)
  {
    x--;
    *q = 1;
  }
  return 0;
}
