// #13751: freeing a pointer made back from an integer frees the object whose
// address the integer holds.
#include <stdint.h>
#include <stdlib.h>

int main(void)
{
  uintptr_t p = (uintptr_t)malloc(4);
  free((void *)p);
  uintptr_t z = 0;
  free((void *)z);
  return 0;
}
