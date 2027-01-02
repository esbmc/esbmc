#include <cassert>
#include <map>
#include <string>
int main()
{
  std::map<int, std::string> m;
  m[2] = "hi";
  assert(*m[2].begin() == 'h');
  return 0;
}
