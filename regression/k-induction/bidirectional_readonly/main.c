unsigned nondet_uint(void);

static void wait_ready(unsigned ready)
{
  do
  {
    __ESBMC_assert(ready != 0, "ready");
  } while (!ready);
}

int main(void)
{
  unsigned ready = nondet_uint();
  __ESBMC_assume(ready != 0);
  wait_ready(ready);
  unsigned x = 0;
  do
  {
    ++x;
    __ESBMC_assert(x != 5, "five");
  } while (x < LIMIT);
}
