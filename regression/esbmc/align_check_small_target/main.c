int main(void)
{
  char small[2] = {1, 2};
  long wide = 7;
  int pick = nondet_int();
  char *p = pick ? small : (char *)&wide;
  if (!pick)
    __ESBMC_assert(*(long *)p == 7, "the wide object is read whole");
  return small[0] - 1;
}
