#include <assert.h>
#include <time.h>
#include <wchar.h>

int main(void)
{
  struct tm date = {0};
  date.tm_mday = 1;
  wchar_t text[8] = L"";
  if (wcsftime(text, 8, L"%Y", &date))
    assert(text[0] == 0);
}
