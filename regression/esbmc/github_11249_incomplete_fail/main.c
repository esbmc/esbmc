/* The solver gives 1024 elements of v[1].a, and no term to read the rest. */
struct s
{
  int c;
  int a[17][64];
};
int nondet_int();
int main()
{
  struct s v[2];
  int k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 2);
  __ESBMC_assert(v[k].a[16][6] != 79, "a");
  return 0;
}
