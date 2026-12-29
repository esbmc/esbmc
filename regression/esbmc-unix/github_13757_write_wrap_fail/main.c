/* #13757: a negative count converts to more bytes than any object holds. */
#include <unistd.h>

int main(void)
{
  char data[4] = {1, 2, 3, 4};
  write(1, data + 2, -1);
  return 0;
}
