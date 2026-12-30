#include <wchar.h>

int main()
{
  const wchar_t *s = L"aab";
  __ESBMC_assert(wcsstr(s, L"ab") == s + 0, "wcsstr");
}
