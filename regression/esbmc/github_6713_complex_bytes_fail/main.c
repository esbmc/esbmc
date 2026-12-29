#include <assert.h>
int main(void)
{
  _Complex float z = 1.0f + 2.0fi;
  unsigned char *b = (unsigned char *)&z;
  b[3] = 0xbf;
  assert(__real__ z == 1);
  return 0;
}
