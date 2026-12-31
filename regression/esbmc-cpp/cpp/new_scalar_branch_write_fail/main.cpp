int nondet_int();

int main()
{
  int *p = new int;
  if (nondet_int())
    *p = 1;
  __ESBMC_assert(*p == 1, "*p is written on one path only");
  delete p;
}
