#include <assert.h>
#include <stdint.h>

int main(void)
{
  double d = 1.5;
  void *p = *(void **)&d;
  assert((uintptr_t)p == 1);
  return 0;
}
