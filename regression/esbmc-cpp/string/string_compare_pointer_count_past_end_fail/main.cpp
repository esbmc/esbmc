#include <string>

int main()
{
  std::string s("abc");
  const char b[2] = {'x', 'y'};
  // The first characters differ, but [b, b + 5) is not a valid range.
  return s.compare(0, 3, b, 5);
}
