#include <assert.h>
#include <locale.h>
#include <wchar.h>

int main(void)
{
  setlocale(LC_ALL, "");
  // The order of another locale is not known.
  assert(wcscoll(L"a", L"B") > 0);
  return 0;
}
