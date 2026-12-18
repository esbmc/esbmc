#include <assert.h>

int main(void)
{
  unsigned __int128 a = 1;
  a <<= 100;
  unsigned __int128 b = a >> 99;
  assert(b == 1);
  __int128 c = -((__int128)1 << 90);
  assert(c < 0 && (c >> 89) == -2);
  return 0;
}
