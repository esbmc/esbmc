/* assert(*p == 0) fails at k = 1; the NULL check raised in its guard first
   exists once p is NULL, at i == 2, and must still get a row (#13100). */
#include <assert.h>

int main(void)
{
  int x = 1;
  int *p = &x;
  for (int i = 0; i < 3; i++)
  {
    if (i == 2)
      p = 0;
    assert(*p == 0);
  }
  return 0;
}
