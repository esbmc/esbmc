#include <cassert>
#include <list>

int main()
{
  std::list<int> a{1, 2};
  auto it = a.insert(a.end(), {3, 4});
  assert(*it == 4);
}
