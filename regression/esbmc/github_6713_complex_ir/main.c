#include <assert.h>
int main(void)
{
  _Complex int z;
  __real__ z = 1;
  __imag__ z = 0x0203;
  unsigned char *b = (unsigned char *)&z;
  assert(b[0] == 1 && b[4] == 3 && b[5] == 2);
  b[4] = 7;
  assert(__real__ z == 1 && __imag__ z == 0x0207);
  assert(*(unsigned long long *)&z == 0x0000020700000001ull);
  *(unsigned long long *)&z = 0x400000003ull;
  assert(__real__ z == 3 && __imag__ z == 4);
  return 0;
}
