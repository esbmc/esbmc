/* A struct in a flattened array, at a symbolic index. */
struct n
{
  int k;
  int *q;
};
int main(void)
{
  int x, y;
  int i;
  struct n a[2][2];
  __ESBMC_assume(i >= 0 && i < 2);
  __ESBMC_assume(a[0][0].q == 0 && a[1][0].q == 0 && a[0][1].q == 0);
  __ESBMC_assume(
    a[0][0].k == 0 && a[1][0].k == 0 && a[0][1].k == 0 && a[1][1].k == 0);
  __ESBMC_assert(a[1][i].q != &x && a[1][i].q != &y, "pointer");
  return 0;
}
