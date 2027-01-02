/* #13725: the normalised year does not fit tm_year, so mktime fails. */
#include <assert.h>
#include <limits.h>
#include <time.h>

int main(void)
{
  struct tm date = {.tm_year = INT_MAX, .tm_mon = 12, .tm_mday = 2};
  assert(mktime(&date) == -1);
  return 0;
}
