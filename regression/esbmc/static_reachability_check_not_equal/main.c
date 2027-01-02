void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  if (x < 0 || x > 2)
    return 0;
  if (x != 0 && 2 != x && x != 1)
    reach_error();
  return 0;
}
