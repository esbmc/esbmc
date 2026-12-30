#include <assert.h>
#include <wctype.h>

int main(void)
{
  // the locale decides whether U+00E9 is a letter
  assert(!iswalpha(0xE9));
}
