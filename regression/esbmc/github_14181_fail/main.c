#include <assert.h>
#include <math.h>

int main(void)
{
  assert(isinf(acosh(1e200)));
}
