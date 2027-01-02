/* #13725: 2038-01-19 10:00, a Tuesday, does not fit a 32-bit time_t in UTC, but
   does in Tokyo, nine hours ahead, so mktime can succeed and set tm_wday. */
#include <assert.h>
#include <time.h>

int main(void)
{
  struct tm date = {
    .tm_year = 138, .tm_mday = 19, .tm_hour = 10, .tm_isdst = -1};
  if (mktime(&date) == -1)
    return 0;
  assert(date.tm_wday != 2);
  return 0;
}
