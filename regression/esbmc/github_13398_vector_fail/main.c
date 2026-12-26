#include <assert.h>
#include <stdint.h>

typedef uintptr_t v2 __attribute__((vector_size(2 * sizeof(uintptr_t))));

int main(void)
{
  int x = 7, y = 8;
  uintptr_t t = (uintptr_t)&x & ~(uintptr_t)3;
  v2 b = {t, 0};
  t = (uintptr_t)&y & ~(uintptr_t)3;
  int *q = (int *)b[0];
  assert(*q == 8);
}
