int nondet_int(void);

/* 3 * x + y decreases, x + y does not. */
int main(void)
{
  int x = nondet_int(), y = nondet_int();
  if (x < 0 || x > 1000 || y < 0 || y > 1000)
    return 0;
  while ((x > 0 || y > 0) && y < 1000000)
  {
    if (x > 0)
    {
      x--;
      y = y + 2;
    }
    else
      y--;
  }
  return 0;
}
