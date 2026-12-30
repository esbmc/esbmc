#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdlib.h>
#include <wchar.h>

int main(void)
{
  assert(wcsnlen(L"abc", 2) == 2 && wcsnlen(L"a", 5) == 1);
  wchar_t *a = wcsdup(L"ab");
  if (a)
  {
    assert(a[1] == L'b' && a[2] == 0);
    free(a);
  }
}
