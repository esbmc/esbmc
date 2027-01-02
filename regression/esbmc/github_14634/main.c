#include <string.h>
#include <assert.h>
int main(void)
{
  double a = 1.5, b = 0.0;
  memcpy((char *)&b + 4, (char *)&a + 4, 4);
  assert(b == 1.5);
}
