/* #13725: difftime overflowed when the times are more than LONG_MAX apart. */
#include <assert.h>
#include <limits.h>
#include <time.h>

int main(void)
{
  assert(difftime(LONG_MAX, -1) < 0);
  return 0;
}
