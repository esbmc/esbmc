/* #13757: write reads count bytes from its buffer. */
#include <unistd.h>

int main(void)
{
  char data[2] = {1, 2};
  write(1, data, 4);
  return 0;
}
