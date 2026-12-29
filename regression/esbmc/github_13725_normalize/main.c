/* #13725: mktime normalised only tm_mon. At noon, daylight saving time
   cannot change the day. */
#include <assert.h>
#include <time.h>

int main(void)
{
  struct tm date = {.tm_year = 124, .tm_mon = 0, .tm_mday = 32, .tm_hour = 12};
  mktime(&date);
  assert(date.tm_year == 124 && date.tm_mon == 1 && date.tm_mday == 1);
  assert(date.tm_wday == 4 && date.tm_yday == 31);
  assert(date.tm_isdst == 0 || date.tm_isdst == 1);
  return 0;
}
