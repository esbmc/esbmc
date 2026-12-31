int nondet_int();

int main()
{
  int *p = new int[3];
  if (nondet_int())
    p[0] = 1;
  __ESBMC_assert(p[0] == 1, "p[0] is written on one path only");
  delete[] p;
}
