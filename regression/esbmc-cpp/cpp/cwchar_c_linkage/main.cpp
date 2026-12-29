#include <cwchar>

int main()
{
  const wchar_t *s = L"aab";
  __ESBMC_assert(std::wcslen(s) == 3, "wcslen");
  __ESBMC_assert(std::wcsstr(s, L"ab") == s + 1, "wcsstr");
}
