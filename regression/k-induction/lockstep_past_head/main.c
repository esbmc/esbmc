// A jump past the head skips the instructions that save the values the loop is
// entered with.
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0;
  if (nondet_int())
  {
    x = 2;
    goto middle;
  }
  while (x < 4 && nondet_int())
  {
    x++;
  middle:
    y++;
  }
  __ESBMC_assert(x <= 4, "bounded");
  return 0;
}
