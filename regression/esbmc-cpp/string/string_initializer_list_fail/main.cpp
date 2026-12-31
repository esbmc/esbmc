#include <cassert>
#include <string>

int main()
{
  std::string a("abc");
  a.append({'\2', 'e'});
  assert(a == "abcee");
}
