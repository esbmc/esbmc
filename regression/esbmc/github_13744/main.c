#include <assert.h>
#include <complex.h>
#include <math.h>

int main(void)
{
  assert(tanh(1000.0) == 1 && tanh(-1000.0) == -1);
  double size = cabs(3e300 + 4e300 * I);
  assert(size > 4.9e300 && size < 5.1e300);
  assert(signbit(sin(-0.0)) && signbit(tanh(-0.0)) && signbit(sinh(-0.0)));
  int quotient = 0;
  remquo(2147483649.0, 1.0, &quotient);
  assert(quotient >= 0 && (quotient & 7) == 1);
  remquo(-5.0, 1.0, &quotient);
  assert(quotient < 0 && (-quotient & 7) == 5);
}
