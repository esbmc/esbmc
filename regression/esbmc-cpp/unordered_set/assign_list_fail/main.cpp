#include <cassert>
#include <unordered_set>
#include <utility>

int main()
{
  std::unordered_set<int> c;
  c.insert(1);
  auto it = c.begin();
  c = {2, 3};
  ++it;
}
