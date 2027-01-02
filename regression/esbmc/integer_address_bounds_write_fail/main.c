#include <stdint.h>
#include <stdlib.h>

int main(void)
{
  char *block = malloc(64 + 15);
  uintptr_t u = ((uintptr_t)block + 15) & ~(uintptr_t)15;
  *(char *)(u + 128) = 1;
  free(block);
  return 0;
}
