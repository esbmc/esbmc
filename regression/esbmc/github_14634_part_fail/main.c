#include <assert.h>
#include <string.h>

int main(void)
{
  double a = 1.5, b = 0.0;
  /* Copies only the low half, which is zero. */
  memcpy(&b, &a, 4);
  assert(b == 1.5);
}
