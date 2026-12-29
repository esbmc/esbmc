int main(void)
{
  int i;
  for (i = 0; i < 10500; i++)
    ;
  __ESBMC_assert(i == 10500, "the range stays exact");
  return 0;
}
