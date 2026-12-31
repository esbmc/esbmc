// #14398: the first call discharges the claim and the second violates it, so an
// inductive step that proves nothing must not list the claim as PASSED.
void check(int x)
{
  __ESBMC_assert(x != 4, "x is not 4");
}

int main(void)
{
  int s = 0;
  check(1);
  for (int i = 0; i < 4; i++)
    s++;
  check(s);
  return 0;
}
