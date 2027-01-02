#include <assert.h>
#include <math.h>

int main(void)
{
  assert(powf(2, 3) == 8);
  assert(atan2f(1, 1) > 1);
  return 0;
}
