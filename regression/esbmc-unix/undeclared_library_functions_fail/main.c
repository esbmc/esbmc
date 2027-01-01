#include <assert.h>
#include <stdlib.h>
int main(void)
{
  double x = drand48();
  assert(x == 0.0 || x >= 1.0 || x < 0.0);
  return 0;
}
