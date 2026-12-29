#define _GNU_SOURCE
#include <assert.h>
#include <string.h>

int main(void)
{
  char a[5];
  assert(stpncpy(a, "ab", 4) == a + 2);
  assert(a[1] == 'b' && a[2] == 0 && a[3] == 0);
  assert(stpncpy(a, "abcd", 3) == a + 3);
  assert(a[2] == 'c' && a[3] == 0);

  char *end = mempcpy(a, "xy", 2);
  assert(end == a + 2);
  assert(a[0] == 'x' && a[1] == 'y' && a[2] == 'c');
}
