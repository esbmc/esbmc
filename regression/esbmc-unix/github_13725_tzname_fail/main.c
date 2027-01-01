/* #13725: tzset left tzname null. */
#include <assert.h>
#include <time.h>

int main(void)
{
  tzset();
  assert(tzname[0] == 0);
  return 0;
}
