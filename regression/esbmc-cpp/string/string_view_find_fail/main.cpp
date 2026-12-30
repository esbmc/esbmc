#include <cassert>
#include <string_view>

int main()
{
  std::string_view s("abcab");
  assert(s.rfind('a') == 0);
}
