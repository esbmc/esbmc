// Equalities and interval bounds are checked in one program and counted apart.
int nondet_int(void);

int main(void)
{
  unsigned i = 0, t = 0;
  while (i < 100 && nondet_int())
  {
    i++;
    t += 2;
  }
  __ESBMC_assert(t <= 200, "range");
  return 0;
}
