/* #13725: localtime's buffer maps back to its time while the date in it is
   unchanged. mktime ignores tm_wday and tm_yday and sets them again. */
#include <assert.h>
#include <time.h>

int main(void)
{
  time_t start = 1700000000;
  struct tm *date = localtime(&start);
  date->tm_wday = 9;
  assert(mktime(date) == start);
  assert(date->tm_wday >= 0 && date->tm_wday <= 6);
  return 0;
}
