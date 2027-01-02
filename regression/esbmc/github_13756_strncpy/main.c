#include <assert.h>
#include <string.h>

int main(void)
{
  char text[32] = "abcdefgh";
  char other[8];

  strncpy(text + 9, text, 9);
  strncpy(text + 8, text, 8);
  strncpy(text + 2, text, 0);
  strncpy(other, text, 8);
  assert(text[8] == 'a' && other[7] == 'h');

  // Only "ab" and its terminator are read.
  char pair[8] = "ab";
  strncpy(pair + 3, pair, 5);
  assert(pair[3] == 'a' && pair[5] == '\0');
}
