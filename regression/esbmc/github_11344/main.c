/* Issue #11344: the counterexample named the inner index of a 2-D store as 0. */
#define SIZE 3

int main()
{
  int matrix[SIZE][SIZE];
  int x, y;
  for (y = 0; y < SIZE; ++y)
    for (x = 0; x < SIZE; ++x)
      matrix[x][y] = 0;
  __ESBMC_assert(matrix[0][0] == 1, "matrix[0][0] == 1");
  return 0;
}
