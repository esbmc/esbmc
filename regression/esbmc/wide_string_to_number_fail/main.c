#include <assert.h>
#include <wchar.h>

int main()
{
  wchar_t *end = 0;
  wcstol(L"7x", &end, 10);
  assert(end == 0);
}
