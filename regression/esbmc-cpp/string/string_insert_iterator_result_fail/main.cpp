#include <cassert>
#include <string>

int main()
{
  std::string a("ab");
  std::string::iterator i = a.insert(a.begin() + 1, 'c');
  assert(*i == 'a');
}
