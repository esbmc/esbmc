int main()
{
  unsigned s = 0;
  for (int i = 0; i < 100; i++)
    s = 1;
  __ESBMC_assert(s <= 1, "after loop");
  return 0;
}
