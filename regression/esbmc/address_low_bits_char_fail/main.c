#include <assert.h>
#include <stdint.h>

int main()
{
  char c;
  assert(((uintptr_t)&c & 1) == 0);
}
