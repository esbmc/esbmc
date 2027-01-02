#include <assert.h>
#include <langinfo.h>
#include <limits.h>
#include <locale.h>
#include <string.h>

int main(void)
{
  struct lconv *conv = localeconv();
  assert(strcmp(conv->decimal_point, ".") == 0);
  assert(conv->thousands_sep[0] == 0 && conv->currency_symbol[0] == 0);
  assert(conv->frac_digits == CHAR_MAX);
  char *charset = nl_langinfo(CODESET);
  (void)charset[0];
  if (setlocale(LC_ALL, ""))
    assert(localeconv()->decimal_point[0] != 0);
  return 0;
}
