/* A recursive call's return must not read the global it writes from an
 * exit state the analysis has not finished (#12676). */
#include <assert.h>

unsigned int count;

void rec(unsigned int low)
{
  if (low >= 2)
  {
    rec(low - 1);
    count = count + 1;
    rec(low - 2);
  }
  else
  {
    int base = 1;
    (void)base;
  }
}

int main(void)
{
  rec(3);
  assert(count == 1);
  return 0;
}
