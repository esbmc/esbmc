#include <assert.h>
#include <wctype.h>

int main(void)
{
  assert(iswalpha(L'g') && !iswalpha(L'7') && iswalnum(L'7'));
  assert(iswdigit(L'7') && !iswdigit(L'a') && iswxdigit(L'a') && !iswxdigit(L'g'));
  assert(iswupper(L'G') && !iswupper(L'g') && iswlower(L'g') && !iswlower(L'G'));
  assert(iswspace(L'\n') && iswblank(L'\t') && !iswblank(L'\n') && iswcntrl(L'\n'));
  assert(iswpunct(L'!') && !iswpunct(L'a') && iswprint(L' ') && !iswgraph(L' '));
  assert(!iswalpha(WEOF) && !iswprint(WEOF));
  assert(towupper(L'g') == L'G' && towupper(L'7') == L'7' && towlower(L'G') == L'g');
  assert(towupper(WEOF) == WEOF && towlower(WEOF) == WEOF);
}
