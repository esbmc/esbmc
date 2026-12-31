// #12188: the loop-head check holds on every visit (12 * sum of i^5 for i <= y
// is the product), so the loop runs three times and y != 3 fails. Interval
// arithmetic took the check to fail at y == 0 and made abort() unconditional.
#include <assert.h>
#include <stdlib.h>

int main()
{
  long long y = 0, x = 0;
  int i = 0;
  while (1)
  {
    if (!(12 * x == y * y * (y + 1) * (y + 1) * (2 * y * y + 2 * y - 1)))
      abort();
    if (!(i < 3))
      break;
    y = y + 1;
    x = y * y * y * y * y + x;
    i++;
  }
  assert(y != 3);
  return 0;
}
