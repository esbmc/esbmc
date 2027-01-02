// #13751: freeing an address made from an integer constant is an invalid free.
#include <stdlib.h>

int main(void)
{
  free((void *)16);
  return 0;
}
