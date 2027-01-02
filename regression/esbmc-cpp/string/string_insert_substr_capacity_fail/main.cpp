#include <string>

int main()
{
  std::string s(100, 'x');
  std::string t(100, 'y');
  s.insert(1, t, 0, 100);
}
