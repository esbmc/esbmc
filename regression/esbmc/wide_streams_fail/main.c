#include <wchar.h>
#include <assert.h>

int main(void)
{
  wint_t c = getwchar();
  assert(c < 128 || c == WEOF);
}
