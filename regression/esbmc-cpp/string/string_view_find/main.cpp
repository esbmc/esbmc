#include <cassert>
#include <string_view>

int main()
{
  std::string_view s("  abcab ");
  assert(s.find('a') == 2 && s.find('a', 3) == 5 && s.rfind('a') == 5);
  assert(s.find("ab", std::string_view::npos) == std::string_view::npos);
  assert(s.rfind("ab", 4) == 2 && s.find_last_of("cb") == 6);

  std::string_view::size_type last = s.find_last_not_of(' ');
  s = s.substr(s.find_first_not_of(' '), last - 1);
  assert(s == "abcab" && s.starts_with('a') && s.ends_with('b'));
  assert(s.compare(3, 2, "ab") == 0);
}
