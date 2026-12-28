/* #13725: difftime overflowed when the times are more than LONG_MAX apart. */
#include <assert.h>
#include <limits.h>
#include <time.h>

int main(void)
{
  assert(difftime(LONG_MAX, -1) > 0);
  assert(difftime(-1, LONG_MAX) < 0);
  assert(difftime(3, 5) == -2.0);
  return 0;
}
