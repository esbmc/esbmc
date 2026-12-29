#include <string_view>
#include <cassert>

int main()
{
  std::string_view sv("abc");
  char c = sv.front();
  assert(c == 'a' || c == 'c');
  return 0;
}
