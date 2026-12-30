#include <assert.h>
#include <locale.h>
#include <string.h>

int main(void)
{
  char b[4096];
  setlocale(LC_ALL, "");
  size_t n = strxfrm(b, "ab", sizeof b);
  assert(n >= sizeof b || b[n] == 0);
}
