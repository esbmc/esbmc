// *p is x, so x goes 3, 5, 5, ...
int main(void)
{
  int x = 3;
  int *p = &x;
  while (x > 0)
  {
    x--;
    *p = 5;
  }
  return 0;
}
