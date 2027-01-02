#include <stdlib.h>
#include <unistd.h>

int main(void)
{
  size_t page = getpagesize();
  char *b = malloc(16 + page);
  if (b)
  {
    b[15] = 0;
    b[16 + page] = 0;
  }
  free(b);
  return 0;
}
