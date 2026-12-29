#include <cassert>
#include <string>
#include <variant>

int main()
{
  std::variant<int, std::string> v = "ab";
  assert(v.index() == 1 && std::get<1>(v) == "ab");
  v = 5;
  assert(v.index() == 0);
  v = "c";
  assert(std::get<std::string>(v) == "c");

  // double to int would narrow, so it is not a candidate.
  std::variant<int, double> w = 1.5f;
  assert(w.index() == 1);
  short s = 3;
  w = s;
  assert(w.index() == 0 && std::get<0>(w) == 3);

  std::variant<std::string, bool> x = "abc";
  assert(x.index() == 0);
}
