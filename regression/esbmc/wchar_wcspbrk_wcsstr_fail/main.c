#include <wchar.h>

int main()
{
  const wchar_t s[] = L"aab";
  wchar_t c = nondet_int();
  const wchar_t needle[] = {L'a', c, 0};
  __ESBMC_assert(wcsstr(s, L"ab") == s + 1, "exact");
  __ESBMC_assert(wcsstr(s, needle) != s + 1, "nondet");
}
