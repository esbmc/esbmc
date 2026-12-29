#include <stdint.h>
#include <stdlib.h>

uintptr_t whole;

int main(void)
{
  whole = (uintptr_t)malloc(4);
  whole = 0;
  return 0;
}
