#define _GNU_SOURCE
#include <assert.h>
#include <string.h>

int main(void)
{
  const char *s = "xAbab";
  assert(strchrnul(s, 'b') == s + 2);
  assert(strchrnul(s, 'z') == s + 5);
  assert(memrchr(s, 'b', 5) == s + 4);
  assert(memrchr(s, 'b', 4) == s + 2);
  assert(memrchr(s, 'b', 2) == NULL);
  assert(strcasestr(s, "aB") == s + 1);
  assert(strcasestr(s, "") == s);
  assert(strcasestr(s, "abc") == NULL);
  assert(memmem(s, 5, "ab", 2) == s + 3);
  assert(memmem(s, 4, "ab", 2) == NULL);
  assert(memmem(s, 1, "", 0) == s);
}
