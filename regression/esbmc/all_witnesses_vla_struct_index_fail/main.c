/* The model gives no value for an index held in an array of structs. */
struct s
{
  int k;
};
int nondet_int();
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n == 2 || n == 3);
  struct s i[n];
  _Bool a[n];
  __ESBMC_assume(i[0].k == 0 || i[0].k == 1);
  __ESBMC_assert(!a[i[0].k], "struct index");
  return 0;
}
