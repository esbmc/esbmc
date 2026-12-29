#include <assert.h>

int main(void)
{
  float f = 0.5f;
  unsigned n = (*(unsigned *)&f >> 23) - 123;
  unsigned i = 0;
  while (i < n)
    i++;
  assert(i == 4);
}
