/* assert(*p == 0) and the checks raised in its guard hold at every k, also
   once p moves to another object at i == 2 (#13100). */
#include <assert.h>

int main(void)
{
  int x = 0, y = 0;
  int *p = &x;
  for (int i = 0; i < 3; i++)
  {
    if (i == 2)
      p = &y;
    assert(*p == 0);
  }
  return 0;
}
