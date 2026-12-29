#include <assert.h>
#include <stdlib.h>

int main(void)
{
  wchar_t w[4], c;
  assert(mbstowcs(w, "ab", 4) == 2);
  assert(w[0] == L'a' && w[1] == L'b' && w[2] == 0);
  assert(mbstowcs(w, "xyz", 2) == 2);
  assert(w[1] == L'y' && w[2] == 0);
  assert(mbstowcs(NULL, "abc", 0) == 3);

  char s[4];
  assert(wcstombs(s, L"cd", 4) == 2);
  assert(s[0] == 'c' && s[1] == 'd' && s[2] == 0);
  assert(wcstombs(NULL, L"abc", 0) == 3);

  assert(mbtowc(&c, "q", 1) == 1 && c == L'q');
  assert(mbtowc(&c, "", 1) == 0 && c == 0);
  assert(mbtowc(&c, "q", 0) == -1 && mblen("q", 1) == 1);
  assert(wctomb(s, L'z') == 1 && s[0] == 'z' && s[1] == 'd');
}
