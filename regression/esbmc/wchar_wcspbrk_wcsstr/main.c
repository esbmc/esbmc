#include <assert.h>
#include <wchar.h>

int main()
{
  const wchar_t s[] = L"aab";
  assert(wcspbrk(s, L"xb") == s + 2);
  assert(wcspbrk(s, L"xy") == NULL);
  assert(wcspbrk(s, L"") == NULL);
  assert(wcsstr(s, L"ab") == s + 1);
  assert(wcsstr(s, L"") == s);
  assert(wcsstr(s + 3, L"") == s + 3);
  assert(wcsstr(s, L"abc") == NULL);
}
