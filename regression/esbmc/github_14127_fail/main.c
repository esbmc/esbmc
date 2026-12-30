#include <assert.h>

int main(void)
{
  unsigned __int128 w = (unsigned __int128)13 << 64;
  int i = 0;
  while (i < (w >> 66))
    i++;
  assert(i == 4);
}
