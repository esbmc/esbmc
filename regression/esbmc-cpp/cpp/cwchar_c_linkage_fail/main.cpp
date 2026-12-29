#include <cwchar>

int main()
{
  const wchar_t *s = L"aab";
  __ESBMC_assert(std::wcslen(s) == 2, "wcslen");
  __ESBMC_assert(std::wcsstr(s, L"ab") == s + 1, "wcsstr");
}
