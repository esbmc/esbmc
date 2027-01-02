#include <cassert>
#include <list>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

template <class It>
auto has_range_append(It it)
  -> decltype(std::declval<std::string &>().append<It>(it, it), std::true_type{});
std::false_type has_range_append(...);

static_assert(decltype(has_range_append("abc"))::value);
static_assert(!decltype(has_range_append(0))::value);

int main()
{
  std::vector<char> chars = {'a', 'b', 'c'};
  std::string s("x");
  s.append(chars.begin(), chars.end());
  assert(s == "xabc");

  std::list<char> suffix = {'d', 'e'};
  s.append(suffix.begin(), suffix.end());
  assert(s == "xabcde");

  s.append(2, int('A'));
  assert(s == "xabcdeAA");
}
