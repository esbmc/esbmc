#include <assert.h>

void h(void)
{
}

int main(void)
{
  assert(__builtin_constant_p(h()));
  return 0;
}
