#include <assert.h>
#include <time.h>

int main(void)
{
  char year[16] = "";
  time_t start = 0;
  struct tm *date = gmtime(&start);
  if (!date)
    return 0;
  year[15] = 'z';
  size_t length = strftime(year, sizeof year - 1, "%Y", date);
  if (length > 0)
  {
    assert(year[0] != '\0');
    assert(year[length] == '\0');
  }
  assert(year[15] == 'z');
  return 0;
}
