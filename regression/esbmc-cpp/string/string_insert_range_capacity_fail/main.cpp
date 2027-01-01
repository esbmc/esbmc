#include <cassert>
#include <string>

int main()
{
  std::string x(100, 'x');
  std::string a(28, 'a');
  a.insert(a.end(), x.begin(), x.end());
}
