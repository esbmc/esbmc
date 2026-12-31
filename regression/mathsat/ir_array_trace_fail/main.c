int nondet_int(void);

int main()
{
  int x[4] = {1, 2, 3, 4};
  int i = nondet_int();
  __ESBMC_assume(i >= 0 && i < 4);
  x[i] = 10;
  __ESBMC_assert(x[2] == 3, "a store at a nondet index can hit x[2]");
  return 0;
}
