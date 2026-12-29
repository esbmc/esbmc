int g[4];
int &elem(int i)
{
  return g[i];
}
bool nondet_bool();

int main()
{
  int a = 0;
  bool c = nondet_bool();

  int *n = &(c ? a : elem(2));
  *n = 2;
  if (c)
    __ESBMC_assert(a == 2, "the lvalue arm was written");
  else
    __ESBMC_assert(a == 2, "the call arm was written");
  return 0;
}
