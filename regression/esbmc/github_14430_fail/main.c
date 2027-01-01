#include <assert.h>

struct table
{
  int (*rows[2])[3];
};

int main(void)
{
  int a[2][3] = {{1, 2, 3}, {4, 5, 6}};
  int b[2][3] = {{7, 8, 9}, {10, 11, 12}};
  int (*rows[2])[3] = {a, &b[0]};
  int (*grid[2][1])[3] = {{b}, {&a[1]}};
  struct table t = {{a, b}};
  assert((char *)(rows[1] + 1) - (char *)rows[1] != sizeof(int[3]));
  assert(rows[1][1] == &b[1][0] && rows[1][1][2] == 12);
  assert((rows[1] + 1)[0][0] == 10);
  assert(grid[1][0][0][1] == 5);
  assert(*t.rows[1][1] == 10);
  return 0;
}
