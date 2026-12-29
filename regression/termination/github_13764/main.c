int nondet_int(void);

int main(void)
{
  int x = nondet_int(), y = nondet_int();
  if (x < 0 || x > 1000 || y < 0 || y > 1000)
    return 0;
  while (x > 0 || y > 0)
  {
    if (x > 0)
      x--;
    else
      y--;
  }
  return 0;
}
