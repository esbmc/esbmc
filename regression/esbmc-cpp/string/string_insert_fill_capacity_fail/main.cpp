#include <string>

int main()
{
  std::string s("xy");
  s.insert(1, std::string::npos, 'c');
}
