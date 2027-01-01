/* The address of an object has the alignment of its declaration, which its
 * size alone does not give (C11 6.2.8, 6.7.5). */
#include <stdint.h>

typedef int v8si __attribute__((vector_size(32)));

_Alignas(32) static int scalar;
_Alignas(64) static char array[64];
static v8si vector;

int main(void)
{
  __ESBMC_assert((uintptr_t)&scalar % 32 == 0, "an int");
  __ESBMC_assert((uintptr_t)array % 64 == 0, "an array");
  __ESBMC_assert((uintptr_t)&vector % 32 == 0, "a vector");
  return 0;
}
