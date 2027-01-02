#include <cassert>
#include <cstring>
#include <cstdlib>
int main()
{
  char buf[8];
  assert(stpcpy(buf, "ab") == buf + 2);
  assert(strnlen("abc", 2) == 2);
  assert(strcasecmp("A", "a") == 0);
  return 0;
}
