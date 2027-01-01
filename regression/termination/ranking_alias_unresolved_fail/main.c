// p moves to x inside the loop, so the prefix does not say what *p is.
int main(void)
{
  int x = 3, z;
  int *p = &z;
  while (x > 0)
  {
    x--;
    p = &x;
    *p = 5;
  }
  return 0;
}
