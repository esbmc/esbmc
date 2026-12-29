/* Issue #11344: valid variant of github_11344. */
#define SIZE 3

int main()
{
  int matrix[SIZE][SIZE];
  int x, y;
  for (y = 0; y < SIZE; ++y)
    for (x = 0; x < SIZE; ++x)
      matrix[x][y] = 0;
  __ESBMC_assert(matrix[0][0] == 0, "matrix[0][0] == 0");
  return 0;
}
