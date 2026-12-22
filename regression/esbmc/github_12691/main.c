/* #12691: &a[0] + 1 on an array of arrays advances by one row. */
#include <assert.h>

typedef int row_t[3];

int main(void)
{
  row_t grid[2];
  grid[0][0] = 10;
  grid[0][1] = 20;
  grid[0][2] = 30;
  grid[1][0] = 40;
  grid[1][1] = 50;
  grid[1][2] = 60;

  row_t *next = &grid[0] + 1;
  assert((*next)[1] == 50);

  row_t *prev = &grid[1] - 1;
  assert((*prev)[1] == 20);
  return 0;
}
