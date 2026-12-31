int main()
{
  int *p = new int;
  __ESBMC_assert(*p == 0, "new int does not initialise the int");
  delete p;
}
