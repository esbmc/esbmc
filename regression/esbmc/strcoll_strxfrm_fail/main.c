#include <assert.h>
#include <string.h>

int main(void)
{
  char x[2];
  // it does not fit, so the contents of x are indeterminate
  assert(strxfrm(x, "ab", sizeof x) == 2);
  assert(x[0] == 'a');
}
