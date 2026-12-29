int nondet_int();
int main()
{
  int n = nondet_int();
  int i = 0;
  while (i < n)
    i++;
  __ESBMC_assume(n > 0 && n < 0);
  __ESBMC_assert(i == n, "post");
}
