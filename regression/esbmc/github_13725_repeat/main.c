/* #13725: a date that mktime normalised stays the same in a second call, and
   whole minutes stay whole. */
#include <assert.h>
#include <time.h>

int main(void)
{
  struct tm date = {.tm_year = 124, .tm_mon = 5, .tm_mday = 5, .tm_hour = -1};
  time_t first = mktime(&date);
  assert(date.tm_sec == 0);
  struct tm copy = date;
  assert(mktime(&copy) == first);
  assert(copy.tm_hour == date.tm_hour && copy.tm_mday == date.tm_mday);
  return 0;
}
