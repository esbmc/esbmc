// After the last k, the diagnosis drops the unproved check() and repeats the
// step. The copied abort() then proved the second claim, which x == 52
// violates.
void abort(void);
int nondet_int(void);

void check(int c)
{
  if (!c)
  {
    __ESBMC_assert(0, "error");
    abort();
  }
}
int main(void)
{
  unsigned x = 0;
  while (nondet_int())
    x++;
  check(x != 50);
  __ESBMC_assert(x != 52, "fifty-two");
  return 0;
}
