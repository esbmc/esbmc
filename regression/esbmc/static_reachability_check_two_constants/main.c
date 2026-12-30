void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

int main(void)
{
  int a = 1, b = 2;
  if (a != b)
    return 0;
  reach_error();
  return 0;
}
