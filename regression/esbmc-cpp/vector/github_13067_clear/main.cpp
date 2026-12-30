#include <cassert>
#include <utility>
#include <vector>

void clear_copy(std::vector<int> v)
{
  v.clear();
  v.push_back(9);
  assert(v.size() == 1 && v[0] == 9);
}

int main()
{
  std::vector<int> v{1, 2};
  clear_copy(v);
  assert(v.size() == 2 && *v.begin() == 1);
  clear_copy(std::vector<int>{3});

  int capacity = v.capacity();
  v.clear();
  assert(v.empty() && v.begin() == v.end());
  assert(v.capacity() == capacity);
  v.clear();

  v.push_back(5);
  auto it = v.begin();
  assert(*it == 5);

  std::vector<int> w(std::move(v));
  v.clear();
  assert(v.empty() && *it == 5 && w.size() == 1);
  v.push_back(6);
  assert(v[0] == 6);
  return 0;
}
