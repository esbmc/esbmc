#include <stddef.h>
#include <cassert>

int main()
{
  nullptr_t none = nullptr;
  int *p = none;
  assert(p != NULL);
  return 0;
}
