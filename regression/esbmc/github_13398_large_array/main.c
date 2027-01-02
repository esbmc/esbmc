#include <assert.h>
#include <stdint.h>

uintptr_t nondet_uintptr(void);

int main(void)
{
  uintptr_t a[65] = {0};
  uintptr_t v = nondet_uintptr();
  a[0] = v;
  int c = 0;
  for (; a[1] < 4; a[1]++)
    c++;
  assert(c == 4 && a[0] == v);
}
