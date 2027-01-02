#include <wchar.h>
#include <assert.h>
#include <stdio.h>
#include <time.h>

int main(void)
{
  wchar_t line[4] = L"abc";
  if (fgetws(line, 4, stdin))
    assert(line[0] == 0 || line[1] == 0 || line[2] == 0 || line[3] == 0);
  else
    assert(line[0] == L'a' && line[2] == L'c');

  wchar_t one[1] = L"x";
  assert(fgetws(one, 1, stdin) == one && one[0] == 0);
  assert(fgetws(line, 0, stdin) == NULL);

  wint_t c = fputwc(L'\u00e9', stdout);
  assert(c == L'\u00e9' || (c == WEOF && ferror(stdout)));
  c = putwchar(L'b');
  assert(c == L'b' || c == WEOF);
  assert(ungetwc(WEOF, stdin) == WEOF);
  assert(fputws(L"text", stdout) >= 0 || ferror(stdout));
  assert(fwide(stdout, 1) != 0);

  struct tm date = {0};
  date.tm_mday = 1;
  wchar_t text[8];
  size_t length = wcsftime(text, 8, L"%Y", &date);
  assert(length < 8);
  if (length)
    assert(text[0] != 0 && text[length] == 0);
}
