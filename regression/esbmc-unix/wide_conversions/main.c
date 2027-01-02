#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

int main(void)
{
  mbstate_t state;
  memset(&state, 0, sizeof(state));
  wchar_t wide = 0;
  assert(mbrtowc(&wide, "ab", 2, &state) == 1 && wide == L'a');
  assert(mbrtowc(&wide, "", 1, &state) == 0 && wide == 0);
  assert(mbrtowc(&wide, "a", 0, &state) == (size_t)-2);
  assert(mbrlen("a", 1, &state) == 1);

  char narrow[8];
  assert(wcrtomb(narrow, L'b', &state) == 1 && narrow[0] == 'b');

  const char *from = "abc";
  wchar_t buffer[4];
  assert(mbsrtowcs(buffer, &from, 2, &state) == 2 && *from == 'c');
  assert(mbsrtowcs(buffer, &from, 4, &state) == 1 && from == NULL);
  assert(buffer[0] == L'c' && buffer[1] == 0);

  const wchar_t *source = L"xy";
  assert(wcsrtombs(NULL, &source, 0, &state) == 2 && source != NULL);
  assert(wcsrtombs(narrow, &source, sizeof(narrow), &state) == 2);
  assert(source == NULL && strcmp(narrow, "xy") == 0);

  assert(btowc('a') == L'a' && btowc(EOF) == WEOF);
  assert(wctob(L'a') == 'a' && wctob(WEOF) == EOF);
  return 0;
}
