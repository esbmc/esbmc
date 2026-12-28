/* #13725: 02:30 does not exist on the day clocks go forward in New York, so
   mktime moves tm_hour. */
#include <assert.h>
#include <time.h>

int main(void)
{
  struct tm date = {
    .tm_year = 124,
    .tm_mon = 2,
    .tm_mday = 10,
    .tm_hour = 2,
    .tm_min = 30,
    .tm_isdst = -1};
  mktime(&date);
  assert(date.tm_hour == 2);
  return 0;
}
