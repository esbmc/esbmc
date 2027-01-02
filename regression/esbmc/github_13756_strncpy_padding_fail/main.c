#include <string.h>

int main(void)
{
  // Only "ab" is copied, but the padding overwrites it.
  char text[8] = "xxxab";
  strncpy(text, text + 3, 5);
}
