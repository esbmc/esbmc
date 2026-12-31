int nondet_int();

int main()
{
  int *zero = new int();
  double *braced = new double{};
  int **null = new int *();
  __ESBMC_assert(*zero == 0, "new int() is zero");
  __ESBMC_assert(*braced == 0.0, "new double{} is zero");
  __ESBMC_assert(*null == nullptr, "new int *() is null");

  int *p = new int;
  int *q = new int;
  *q = 7;
  int c = nondet_int();
  if (c)
    *p = 1;
  else
    *p = 2;
  __ESBMC_assert(*p == (c ? 1 : 2), "*p is the value of the path taken");
  __ESBMC_assert(*q == 7, "a write to *p leaves *q");

  delete zero;
  delete braced;
  delete null;
  delete p;
  delete q;
}
