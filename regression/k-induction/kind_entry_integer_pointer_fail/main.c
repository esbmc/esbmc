#include <assert.h>

// The first test protects the read behind it: u leaves x in the loop.
int main(void)
{
  char x[2] = {1, 1};
  unsigned long b = (unsigned long)x, u = b;
  while (u >= b + 2 || *(char *)u != 0)
  {
    u++;
    assert(u != b + 9);
  }
}
