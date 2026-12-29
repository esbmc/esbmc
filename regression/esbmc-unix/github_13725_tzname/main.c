/* #13725: tzset left tzname null. */
#include <assert.h>
#include <string.h>
#include <time.h>

int main(void)
{
  tzset();
  assert(strlen(tzname[0]) >= 3);
  assert(strlen(tzname[1]) >= 3);
  return 0;
}
