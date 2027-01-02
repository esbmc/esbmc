#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c[1] = 1;
  c[2] = 2;
  std::unordered_map<int, int>::const_iterator it = c.find(1);
  c.erase(1);
  ++it;
}
