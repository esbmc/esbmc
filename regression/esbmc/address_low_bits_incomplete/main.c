#include <assert.h>
#include <stdint.h>

struct incomplete;
extern struct incomplete object;

int main()
{
  uintptr_t p = (uintptr_t)&object;
  assert((char *)((p + 7) & ~(uintptr_t)7) != 0);
  assert((p & 1) == p % 2);
}
