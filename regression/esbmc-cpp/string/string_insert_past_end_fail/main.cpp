#include <cassert>
#include <string>

int main()
{
  std::string a("ab");
  a.insert(a.end() + 1, 'c');
}
