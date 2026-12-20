#include <assert.h>
long nondet_long();
int main()
{
  long u = 2, m = 3, c = 4;
  int a[2][3][u][m][c];
  long i = nondet_long(), j = nondet_long();
  __ESBMC_assume(i >= 0 && i < 2 && j >= 0 && j < c);
  a[i][2][1][2][j] = 7;
  int *f = &a[0][0][0][0][0];
  assert(f[(((i * 3 + 2) * u + 1) * m + 2) * c + j] != 7);
  return 0;
}
