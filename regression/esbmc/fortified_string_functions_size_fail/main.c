#include <string.h>

struct s
{
  char a[4], b[4];
};

int main(void)
{
  struct s x;
  // overflows the member, which the check aborts on
  __builtin___memcpy_chk(x.a, "abcde", 6, __builtin_object_size(x.a, 1));
}
