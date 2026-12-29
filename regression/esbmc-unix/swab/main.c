#define _GNU_SOURCE
#include <assert.h>
#include <unistd.h>
int main(void)
{
  char a[5] = {1, 2, 3, 4, 5}, b[5] = {0};
  swab(a, b, 4);
  assert(b[0] == 2 && b[1] == 1 && b[2] == 4 && b[3] == 3 && b[4] == 0);
  swab(a, a, 2);
  assert(a[0] == 2 && a[1] == 1);
  swab(a, b, -2);
  assert(b[0] == 2);
}
