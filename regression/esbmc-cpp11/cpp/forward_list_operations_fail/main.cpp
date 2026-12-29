#include <cassert>
#include <forward_list>

int main()
{
  std::forward_list<int> f{3, 1, 2};
  f.sort();
  assert(f.front() == 3);
}
