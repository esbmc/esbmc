#include <assert.h>

/* Aligned read of the array that github_12337_fail misaligns: no element is
 * nil, so this pins the element-by-element values. */

struct S
{
  char a;
  int b;
  int c;
};

struct T
{
  int x[2];
};

int main(void)
{
  struct S s = {1, 2, 3};
  struct T t = *(struct T *)((char *)&s + 4);
  assert(t.x[0] == 2 && t.x[1] == 3);
  return 0;
}
