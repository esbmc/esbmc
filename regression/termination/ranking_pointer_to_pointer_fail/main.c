int main(void)
{
  int x = 1, y = 0;
  int *p = &y;
  int **pp = &p;
  *pp = &x;
  while (x > 0)
  {
    x--;
    *p = 1;
  }
  return 0;
}
