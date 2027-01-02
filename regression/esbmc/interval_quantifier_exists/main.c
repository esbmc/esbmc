int main(void)
{
  int i = 5;
  _Bool r = __ESBMC_exists(&i, i == 3);
  __ESBMC_assert(r, "some i is 3");
  return 0;
}
