#include <assert.h>
#include <stdint.h>
struct Node { int *a, *b; };
int main(void)
{
  int x = 0, y = 0;
  uintptr_t m[2] = {0, 0};
  struct Node t = {&x, &y};
  *(struct Node *)m = t;
  int *q = (int *)m[1];
  *q = 1;
  assert(y == 1 && x == 0);
}
