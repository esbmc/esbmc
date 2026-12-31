int nondet_int();

int main()
{
  int *p = new int[3];
  bool first = nondet_int();
  if (first)
    p[0] = 1;
  __ESBMC_assert(!first || p[0] == 1, "the write holds on its path");

  if (nondet_int())
    p[1] = 5;
  else
    p[1] = 6;
  __ESBMC_assert(p[1] == 5 || p[1] == 6, "both arms survive the join");
  __ESBMC_assert(!first || p[0] == 1, "p[0] is kept");
  delete[] p;
}
