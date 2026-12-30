void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

double nondet_double(void);

int main(void)
{
  double x = nondet_double();
  if (!(x < 5.0))
    if (!(x > 3.0))
      reach_error();
  return 0;
}
