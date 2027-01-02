#include <assert.h>
#include <string.h>
struct x
{
  char c;
  _Complex float f;
};
int main(void)
{
  _Complex int z;
  __real__ z = 5;
  __imag__ z = 6;
  memset(&z, 1, sizeof z);
  assert(__real__ z == 0x01010101);
  struct x s;
  s.f = 1.0f + 2.0fi;
  memset(&s, 0, sizeof s);
  assert(__real__ s.f == 0);
  assert(__imag__ s.f == 0 && __imag__ z == 0x01010101);
  return 0;
}
