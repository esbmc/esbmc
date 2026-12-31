#include <cassert>
#include <string>

char nondet_char();

int main()
{
  std::string s("ab");
  char c = nondet_char();
  s.push_back(c);
  s.pop_back();
  assert(s == "ab");
  s.pop_back();
  s.shrink_to_fit();
  assert(s.size() == 1 && s.back() == 'a');

  s += "bc";
  int n = 0;
  for (std::string::const_iterator i = s.cbegin(); i != s.cend(); ++i)
    n = n * 10 + (*i - 'a' + 1);
  assert(n == 123);
  assert(*s.crbegin() == 'c');
  std::string r(s.crbegin(), s.crend());
  assert(r == "cba");
  return 0;
}
