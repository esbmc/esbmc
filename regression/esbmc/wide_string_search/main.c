#include <assert.h>
#include <wchar.h>

int main(void)
{
  assert(wcsspn(L"aabc", L"ab") == 3 && wcsspn(L"", L"a") == 0);
  assert(wcscspn(L"aabc", L"cb") == 2 && wcscspn(L"aa", L"b") == 2);

  wchar_t a[] = L" ab,c", *p;
  assert(wcstok(a, L", ", &p) == a + 1);
  assert(wcscmp(a + 1, L"ab") == 0);
  assert(wcstok(NULL, L", ", &p) == a + 4);
  assert(wcstok(NULL, L", ", &p) == NULL);

  wchar_t b[5] = L"x";
  assert(wcsncat(b, L"yzw", 2) == b);
  assert(wcscmp(b, L"xyz") == 0);
}
