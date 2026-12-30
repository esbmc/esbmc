#include <assert.h>
#include <wchar.h>

int main()
{
  const wchar_t *text = L" -12,0x1f;";
  wchar_t *end;
  assert(wcstol(text, &end, 10) == -12 && end == text + 4);
  assert(wcstoul(end + 1, &end, 0) == 31 && *end == L';');
  assert(wcstoll(L"99999", 0, 10) == 99999 && wcstoull(L"z", 0, 36) == 35);
  assert(wcstod(L"2.5e1x", &end) == 25.0 && *end == L'x');
  assert(wcstof(L"0.5", 0) == 0.5f && wcstold(L"4", 0) == 4.0L);
  // An Arabic digit is no digit here.
  text = L"\x0661";
  assert(wcstol(text, &end, 10) == 0 && end == text);
}
