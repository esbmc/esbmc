/* #13725: mktime left tm_mday out of its range. */
#include <assert.h>
#include <time.h>

int main(void)
{
  struct tm date = {.tm_year = 124, .tm_mon = 0, .tm_mday = 32};
  if (mktime(&date) == -1)
    return 0;
  assert(date.tm_mday == 32);
  return 0;
}
