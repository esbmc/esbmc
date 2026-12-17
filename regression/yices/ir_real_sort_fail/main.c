double nondet_double(void);

int main()
{
  double x = nondet_double();
  __ESBMC_assume(x > 1.0 && x < 2.0);
  __ESBMC_assert(x == 1.0 || x == 2.0, "a double lies strictly between 1 and 2");
  return 0;
}
