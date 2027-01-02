#include <assert.h>
char x[2] = {1, 1};

// u starts at x and leaves it. The step must not take p to point into x in the
// rounds that do not read it: that hides i == 12.
int main(void)
{
  unsigned long b = (unsigned long)x, u = b;
  for (unsigned i = 0; i < 20; i++)
  {
    char *p = (char *)u;
    int in = u < b + 2;
    if (in && *p == 7)
      return 0;
    u++;
    assert(i != 12);
  }
  return 0;
}
