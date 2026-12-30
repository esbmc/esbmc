#include <cassert>
#include <unordered_set>

int main()
{
  std::unordered_set<int> c;
  c.reserve(2);
  c.insert(1);
  c.insert(2);
  auto it = c.begin();
  c.insert(3); // one more than reserved
  assert(*it == 1 || *it == 2);
}
