#include <cassert>
#include <string>
#include <string_view>

int main()
{
  std::string s = "abc";
  std::string_view v = s;
  assert(s.contains("bc") && s.contains('a') && s.contains(v));
  assert(!s.contains("ac") && !s.contains('z'));
  assert(v.contains("bc") && v.contains('a') && !v.contains("ca"));
}
