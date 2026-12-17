#include <string_view>
#include <cassert>

int main()
{
  std::string_view sv("abc");
  char c = sv[2];
  assert(c == 'a' || c == 'c');
  return 0;
}
