// The generator does not see that *p is y, so its candidate is wrong.
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0;
  unsigned *p = &y;
  while (x < 7 && nondet_int())
  {
    x++;
    y++;
    if (x == 5)
      *p += 1;
  }
  __ESBMC_assert(y == x || x >= 5, "equal before the extra step");
  return 0;
}
