int main(void)
{
  int x = 1;
  int *p = &x;
  __ESBMC_assert(*p == 0, "dereference failure: not a memory error");
  return 0;
}
