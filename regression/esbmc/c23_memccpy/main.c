#include <assert.h>
#include <string.h>

int main(void)
{
  char to[8];
  assert(memccpy(to, "key=1", '=', 6) == to + 4);
  assert(to[3] == '=' && !memccpy(to, "abc", 'x', 3));
  return 0;
}
