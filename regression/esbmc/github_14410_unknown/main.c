void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);
static int counter = 0;

void ldv_assert(int expr)
{
  if (!expr)
    reach_error();
}

int main(void)
{
  while (nondet_int())
    ;
  if (nondet_int())
    counter = 1;
  ldv_assert(counter == 0);
  return 0;
}
