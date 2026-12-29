#include <assert.h>
#include <math.h>

int main(void)
{
  int quotient = 0;
  remquo(2147483649.0, 1.0, &quotient);
  assert(quotient < 0);
}
