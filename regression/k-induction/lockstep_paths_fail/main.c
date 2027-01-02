int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0;
  while (nondet_int())
  {
    x++;
    if (x == 4)
      y += 2;
    else
      y++;
  }
  __ESBMC_assert(x == y, "equal");
  return 0;
}
