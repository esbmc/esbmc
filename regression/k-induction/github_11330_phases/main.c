int nondet_int();
void f(int v) { __ESBMC_assert(v > 0, "pos"); }
int main()
{
  int n = nondet_int();
  int i = 0;
  while (i < n && i < 3)
    i++;
  f(5);
  __ESBMC_assume(n > 0 && n < 0);
  f(n);
}
