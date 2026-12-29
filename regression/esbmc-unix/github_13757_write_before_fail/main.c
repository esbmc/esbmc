/* #13757: write starting one byte before its buffer. */
#include <unistd.h>

int main(void)
{
  char data[2] = {1, 2};
  write(1, data - 1, 2);
  return 0;
}
