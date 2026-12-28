/* GitHub #12908: %s reads the bytes of a wide literal's element. */
#include <assert.h>
#include <stdio.h>
#include <wchar.h>

int main(void)
{
  int n = printf("%s", (char *)&L"abc"[1]);
  assert(n != 1);
  return 0;
}
