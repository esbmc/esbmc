#include <assert.h>
#include <time.h>

int main(void)
{
  char year[16] = "zzzz";
  time_t start = 0;
  struct tm *date = gmtime(&start);
  if (!date)
    return 0;
  if (strftime(year, sizeof year, "%Y", date) == 4)
    assert(year[0] == 'z');
  return 0;
}
