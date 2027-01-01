#include <string.h>

int main(void)
{
  char text[32] = "abcdefgh";
  memcpy(text + 2, text, 6);
}
