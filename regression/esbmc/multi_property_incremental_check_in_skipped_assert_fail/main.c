/* assert(*p == 0) fails at k = 1 and asserts nothing at a larger k, but the
   bounds check raised in its guard is still solved there: it fails at
   i == 2. */
#include <assert.h>

int main()
{
  int a[2] = {5, 5};
  int *p = a;
  for (int i = 0; i < 3; i++)
  {
    assert(*p == 0);
    p++;
  }
  return 0;
}
