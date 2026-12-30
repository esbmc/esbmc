#include <assert.h>
#include <string.h>

int main(void)
{
  char a[4] = "abc";
  __builtin___memset_chk(a, 0, 4, __builtin_object_size(a, 0));
  // the call cleared it
  assert(a[0] == 'a');
}
