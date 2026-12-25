#include <assert.h>
#include <inttypes.h>

int main(void)
{
  char init = 'x';
  char *umax_end = &init, *imax_end = &init;

  strtoumax("12", &umax_end, 10);
  strtoimax("34", &imax_end, 10);
  /* Both conversions stop at the terminator. */
  assert(*umax_end != 0 || *imax_end != 0);
  return 0;
}
