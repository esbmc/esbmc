// The inner loop is entered again with other values each time.
unsigned nondet_uint(void);
int nondet_int(void);

int main(void)
{
  unsigned total = 0;
  while (nondet_int())
  {
    unsigned start = nondet_uint(), x = start, y = 0;
    while (nondet_int())
    {
      x++;
      y++;
    }
    __ESBMC_assert(x - start == y, "inner distance");
    total++;
  }
  return 0;
}
