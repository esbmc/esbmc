#include <assert.h>
#include <wchar.h>

int main(void)
{
  wchar_t a[] = L"a,b", *p;
  wcstok(a, L",", &p);
  // the delimiter was overwritten
  assert(a[1] == L',');
}
