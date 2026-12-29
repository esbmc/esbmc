#include <assert.h>
#include <stdlib.h>

int main(void)
{
  wchar_t w[4];
  // the byte may be invalid
  assert(mbstowcs(w, "a\xe9", 4) == 2);
}
