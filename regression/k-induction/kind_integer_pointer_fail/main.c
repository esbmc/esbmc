#include <assert.h>
char x[2] = {1, 1};

// u starts at x and leaves it. The step must not take (char *)u to point into x
// where the program does not read it: that hides u == b + 9.
int main(void)
{
  unsigned long b = (unsigned long)x, u = b;
  while (u >= b + 2 || u < b || *(char *)u != 0)
  {
    u++;
    assert(u != b + 9);
  }
  return 0;
}
