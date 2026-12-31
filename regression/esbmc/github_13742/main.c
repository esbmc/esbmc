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
  // 10^-325 is less than any double, but the number is not.
  double tiny = strtod("1000000000000000000e-325", NULL);
  assert(tiny > 0.9e-307 && tiny < 1.1e-307 && errno == 0);
  assert(strtod("0x3p-1074", NULL) == 0x1.8p-1073 && errno == 0);
  assert(strtod("-1e999", NULL) == -HUGE_VAL && errno == ERANGE);
}
