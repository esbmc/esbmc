void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

int main(void)
{
  int v = nondet_int() ? 200 : 210;
  signed char c = (signed char)v;
  if (c > 0)
    reach_error();
  unsigned u = (unsigned)c;
  if (u < 4294967000u)
    reach_error();
  return 0;
}
