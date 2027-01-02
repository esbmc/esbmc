#include <assert.h>
int main(void)
{
  signed char x = -39;
  unsigned char c = (unsigned char)x;
  assert(c == 217);
  assert(c >= 128);
  return 0;
}
