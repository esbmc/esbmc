#include <assert.h>
#include <math.h>

int main(void)
{
  assert(!signbit(tanh(-0.0)));
}
