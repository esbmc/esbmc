/* #12430 */
int nondet_int();
void f(int v) { __ESBMC_assert(v > 0, "pos"); }
int main()
{
  f(-1);
  int y = nondet_int();
  __ESBMC_assume(y > 0 && y < 0);
  f(y);
}
