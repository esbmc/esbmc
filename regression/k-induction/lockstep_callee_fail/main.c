int nondet_int(void);
unsigned x, y;

void skew(void)
{
  if (x == 5)
    y++;
}

int main(void)
{
  while (nondet_int())
  {
    x++;
    y++;
    skew();
  }
  __ESBMC_assert(y == x, "equal");
  return 0;
}
