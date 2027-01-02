#include <assert.h>
#include <string.h>

int main(void)
{
  char text[32] = "abcdefgh";
  char other[8] = "x";

  // Three characters are read; none is overwritten.
  strncat(text, text + 2, 3);
  strncat(text, text, 0);
  strncat(other, text, 4);
  assert(text[8] == 'c' && text[11] == '\0' && other[4] == 'd');
}
