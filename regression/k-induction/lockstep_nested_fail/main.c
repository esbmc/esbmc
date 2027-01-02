// The values the inner loop was first entered with are not those of later
// entries.
unsigned nondet_uint(void);
int nondet_int(void);

int main(void)
{
  unsigned x = 0, y = 0, outer = 0;
  while (nondet_int())
  {
    while (nondet_int())
    {
      x++;
      y++;
    }
    __ESBMC_assert(x == y, "equal");
    outer++;
    if (outer == 3)
      y = 7;
  }
  return 0;
}
