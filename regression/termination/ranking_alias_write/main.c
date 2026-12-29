int main(void)
{
  int x = 3, z;
  int *p = &z;
  while (x > 0)
  {
    x--;
    *p = 5;
  }
  return 0;
}
