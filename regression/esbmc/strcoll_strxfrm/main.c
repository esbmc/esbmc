#include <assert.h>
#include <string.h>

int main(void)
{
  assert(strcoll("a", "b") < 0 && strcoll("b", "a") > 0);
  assert(strcoll("ab", "ab") == 0);

  char x[4], y[4];
  assert(strxfrm(NULL, "ab", 0) == 2);
  assert(strxfrm(x, "ab", sizeof x) == 2);
  assert(strxfrm(y, "ac", sizeof y) == 2);
  assert(strcmp(x, y) < 0);
}
