#include <assert.h>
int main(void)
{
  _Complex float z = 1.0f + 2.0fi;
  float *re = &__real__ z, *im = &__imag__ z;
  assert(im - re == 1);
  assert(*im == 2);
  *im = 5;
  assert(__real__ z == 1 && __imag__ z == 5);
  assert(re[1] == 5);
  return 0;
}
