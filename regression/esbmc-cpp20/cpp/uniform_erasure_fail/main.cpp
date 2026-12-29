#include <cassert>
#include <string>

int main()
{
  std::string s = "aba";
  std::erase(s, 'a');
  assert(s.size() == 2);
}
