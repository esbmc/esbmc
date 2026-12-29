#include <cassert>
#include <string>

int main()
{
  std::string s("abc");
  const char b[2] = {'a', 'b'}; // no terminator
  assert(s.compare(0, 2, b, 2) == 0);
  assert(s.compare(0, 2, "abx", 2) == 0);
  assert(s.compare(0, std::string::npos, "abx", 2) > 0);
  assert(s.compare(0, 0, b, 0) == 0);
  assert(std::string("a\0c", 3).compare(0, 3, "a\0d", 3) < 0);
}
