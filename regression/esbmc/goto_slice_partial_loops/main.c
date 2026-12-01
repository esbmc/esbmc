int main(void)
{
  int i = 0;
  while (1)
    i++;
  __ESBMC_assert(1, "reached past the loop");
  return 0;
}
