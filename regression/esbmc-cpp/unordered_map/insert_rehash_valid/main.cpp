#include <cassert>
#include <unordered_map>

int main()
{
  std::unordered_map<int, int> c;
  c.reserve(2);
  c.insert({1, 1});
  auto it = c.begin();
  c.insert({2, 2});
  assert(it->first == 1);
  c.erase(2);
  c.insert({3, 3});
  c.insert({1, 1}); // inserts nothing
  assert(it->first == 1);
  const int &r = it->second;
  c.insert({4, 4}); // may rehash, which keeps references valid
  assert(r == 1);
  it = c.find(1);
  assert(it->first == 1);

  std::unordered_map<int, int> d(2);
  d.insert({1, 1});

  std::unordered_map<int, int> e(d);
  it = e.begin();
  e.insert({2, 2});
  assert(it->first == 1);
}
