int main()
{
  int **p = new int *;
  __ESBMC_assert(*p == nullptr, "new int * does not initialise the pointer");
  delete p;
}
