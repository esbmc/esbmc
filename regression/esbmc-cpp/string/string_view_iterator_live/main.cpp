#include <cassert>
#include <string_view>

int main()
{
  std::string_view sv("abcdef");
  std::string_view mid = sv.substr(1, 3);
  int n = 0;
  for (std::string_view::const_iterator it = mid.begin(); it != mid.end(); ++it)
    n += *it - 'a';
  assert(n == 1 + 2 + 3);
  assert(*(mid.end() - 1) == 'd');
  assert(mid.begin()[2] == 'd');
  assert(mid.end() - mid.begin() == 3);
  const char *p = mid.begin();
  assert(*p == 'b');
  return 0;
}
