/* #13757: write of exactly the buffer, of a part of it and of no bytes. */
#include <unistd.h>

int main(void)
{
  char data[4] = {1, 2, 3, 4};
  write(1, data, sizeof data);
  write(1, data + 2, 2);
  write(1, data + 4, 0);
  return 0;
}
