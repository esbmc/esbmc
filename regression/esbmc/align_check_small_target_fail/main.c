int main(void)
{
  char small[2] = {1, 2};
  long wide = 7;
  char *p = nondet_int() ? small : (char *)&wide;
  return *(long *)p == 7;
}
