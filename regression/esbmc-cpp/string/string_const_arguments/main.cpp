#include <cassert>
#include <string>

int main()
{
  const std::string a = "hello", b = "l";
  assert(a.find(b) == 2 && a.rfind(b) == 3);
  assert(a.find(std::string("lo")) == 3);
  assert(b < "m" && b > "k" && "k" < b && "m" > b);
  assert(std::string("b") > "a");

  char last[] = "ab", none[] = "z";
  std::string s = "babb";
  assert(s.rfind(last) == 1);
  assert(s.rfind(none) == std::string::npos);
}
