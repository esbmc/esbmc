int nondet_int();
void f(int x) { __ESBMC_assert(x > 0, "pos"); }
int main()
{
  int z = nondet_int();
  __ESBMC_assume(z > 5);
  f(z);
  int y = nondet_int();
  __ESBMC_assume(y > 0 && y < 0);
  f(y);
}
