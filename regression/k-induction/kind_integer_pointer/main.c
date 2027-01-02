#include <assert.h>
char x[2] = {1, 1};

// u starts at x and leaves it after two steps, where the loop ends.
int main(void)
{
  unsigned long b = (unsigned long)x, u = b;
  while (u < b + 2 && *(char *)u != 0)
  {
    u++;
    assert(u <= b + 2);
  }
  return 0;
}
