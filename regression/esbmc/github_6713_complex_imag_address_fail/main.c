#include <assert.h>
int main(void)
{
  _Complex float z = 1.0f + 2.0fi;
  assert(&__imag__ z == &__real__ z);
  return 0;
}
