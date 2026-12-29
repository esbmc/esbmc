/* GitHub #12908: %ls does not stop at the first zero byte. */
#include <assert.h>
#include <stdio.h>
#include <wchar.h>

int main(void)
{
  _Alignas(wchar_t) char src[12] = {'a', 0, 0, 0, 'b'};
  int n = printf("%ls", (wchar_t *)src);
  assert(n != 2);
  return 0;
}
