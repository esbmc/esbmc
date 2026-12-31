int f(void)
{
  return 5;
}

int main(void)
{
  int x = 1;
  while (x > 0)
  {
    x--;
    x = f();
  }
  return 0;
}
