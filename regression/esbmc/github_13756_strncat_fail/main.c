#include <string.h>

int main(void)
{
  // The first character written replaces the terminator that is read.
  char text[32] = "abcdefgh";
  strncat(text, text + 2, 8);
}
