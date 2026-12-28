#include <assert.h>
#include <string.h>

int main(void)
{
  char text[32] = "abcdefgh";
  char other[8];

  memcpy(text + 8, text, 8);
  memcpy(text, text + 8, 8);
  memcpy(text + 2, text, 0);
  memcpy(other, text, 8);
  memmove(text + 2, text, 6);
  assert(text[2] == 'a' && text[8] == 'a' && other[7] == 'h');
}
