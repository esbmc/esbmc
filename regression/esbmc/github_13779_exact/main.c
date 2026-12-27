int main(void)
{
  int i;
  for (i = 0; i < 9000; i++)
    ;
  __ESBMC_assert(i == 9000, "the range stays exact");
  return 0;
}
