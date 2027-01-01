#include <assert.h>
#include <wchar.h>

int main(void)
{
  assert(wcscoll(L"a", L"b") < 0 && wcscoll(L"ab", L"ab") == 0);
  assert(wcscasecmp(L"aB", L"Ab") == 0 && wcscasecmp(L"a", L"B") < 0);
  assert(wcsncasecmp(L"abX", L"ABy", 2) == 0);
  wchar_t same = nondet_int();
  assert(wcsncasecmp(&same, &same, 1) == 0);

  wchar_t copy[4];
  assert(wcpcpy(copy, L"ab") == copy + 2 && copy[1] == L'b');
  assert(wcpncpy(copy, L"c", 4) == copy + 1 && copy[3] == 0);
  assert(wcsxfrm(copy, L"ba", 4) == 2 && copy[0] == L'b');
  assert(wcsxfrm(NULL, L"abc", 0) == 3);
  return 0;
}
