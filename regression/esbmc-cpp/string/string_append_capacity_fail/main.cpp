#include <string>

int main()
{
  std::string a(100, 'a');
  std::string x(28, 'x');
  a.append(x, 0, std::string::npos);
}
