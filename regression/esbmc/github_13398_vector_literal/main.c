#include <assert.h>
#include <stdint.h>
#define M(p) ((uintptr_t)(p) & ~(uintptr_t)3)
typedef uintptr_t v2 __attribute__((vector_size(2 * sizeof(uintptr_t))));
int main(void)
{
  int x = 7;
  v2 b = {M(&x), 0};
  int *q = (int *)b[0];
  assert(*q == 7);
}
