/* C11 7.22.1.3: the forms strtod reads, and where it stops. */
#include <assert.h>
#include <errno.h>
#include <math.h>
#include <stdlib.h>

int main(void)
{
  char *end;
  const char *none = " x";
  assert(strtod(none, &end) == 0 && end == none);
  assert(strtod("0x1.8p1z", &end) == 3 && *end == 'z');
  assert(strtod("0xg", &end) == 0 && *end == 'x');
  assert(strtod("1e+", &end) == 1 && *end == 'e');
  assert(strtod("-Infinity", &end) == -INFINITY && *end == '\0');
  assert(isnan(strtod("nan(1)", &end)) && *end == '\0');
  errno = 0;
  assert(strtod("-2.5e1", NULL) == -25 && errno == 0);
  assert(strtod("-1e999", NULL) == -HUGE_VAL && errno == ERANGE);
}
