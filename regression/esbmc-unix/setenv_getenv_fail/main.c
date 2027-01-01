#include <assert.h>
#include <stdlib.h>

int main(void)
{
  // Does not replace a value from outside.
  if (setenv("MODE", "fast", 0) == 0)
    assert(getenv("MODE")[0] == 'f');
  return 0;
}
