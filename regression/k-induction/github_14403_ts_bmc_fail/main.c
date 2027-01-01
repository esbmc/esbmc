// #14403: --forward-condition must not turn off the assertions of a strategy.
int main(void)
{
  int s = 0;
  for (int i = 0; i < 4; i++)
    s++;
  __ESBMC_assert(s != 4, "s is not 4");
  return 0;
}
