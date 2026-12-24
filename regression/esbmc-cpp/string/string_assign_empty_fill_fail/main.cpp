#include <cassert>
#include <string>

int main()
{
  std::string a("xy");
  a.assign(0, 'c');
  assert(!a.empty());
}
