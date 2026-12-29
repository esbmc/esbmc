#include <cassert>
#include <map>

typedef std::multimap<int, int> C;

int main()
{
  std::pair<int, int> v[] = {std::make_pair(2, 20), std::make_pair(1, 10)};
  C a(v, v + 2);
  assert(a.size() == 2 && a.begin()->first == 1);

  // a range that does not start at the first element
  C b(++a.begin(), a.end());
  assert(b.size() == 1 && b.begin()->first == 2);

  b.insert(v + 1, v + 2);
  assert(b.size() == 2 && b.begin()->second == 10);
}
