#include <string.h>

int main(void)
{
  char text[16];
  strerror_r(2, text, 64);
}
