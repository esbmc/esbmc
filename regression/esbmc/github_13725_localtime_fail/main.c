/* #13725: mktime ignored a field edited in localtime's buffer. */
#include <assert.h>
#include <time.h>

int main(void)
{
  time_t start = 1700000000;
  struct tm *date = localtime(&start);
  date->tm_mday += 30;
  time_t end = mktime(date);
  assert(end == start || end == -1);
  return 0;
}
