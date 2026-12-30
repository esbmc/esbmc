#include <assert.h>
#include <string.h>

#define SIZE(p) __builtin_object_size(p, 0)

int main(void)
{
  char a[8], b[8];
  __builtin___memset_chk(a, 'x', 3, SIZE(a));
  __builtin___memcpy_chk(a + 3, "yz", 3, SIZE(a + 3));
  assert(strcmp(a, "xxxyz") == 0);
  __builtin___memmove_chk(a + 1, a + 3, 3, SIZE(a + 1));
  assert(strcmp(a, "xyz") == 0);
  __builtin___strcpy_chk(b, a, SIZE(b));
  __builtin___strcat_chk(b, "1", SIZE(b));
  __builtin___strncat_chk(b, "234", 1, SIZE(b));
  assert(strcmp(b, "xyz12") == 0);
  assert(__builtin___stpcpy_chk(b, "ab", SIZE(b)) == b + 2);
  __builtin___strncpy_chk(b, "c", 1, SIZE(b));
  assert(strcmp(b, "cb") == 0);
}
