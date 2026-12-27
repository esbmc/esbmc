void reach_error(void)
{
  __ESBMC_assert(0, "reach_error");
}
int nondet_int(void);

static void nothing(void)
{
}

int main(void)
{
  (nondet_int() ? nothing : reach_error)();
  return 0;
}
