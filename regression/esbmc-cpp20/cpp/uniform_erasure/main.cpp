#include <cassert>
#include <deque>
#include <list>
#include <string>
#include <unordered_set>
#include <vector>

int main()
{
  auto odd = [](int x) { return x % 2 != 0; };
  std::vector<int> v{1, 2, 1, 4};
  assert(std::erase(v, 1) == 2);
  assert(v.size() == 2 && v[0] == 2 && v[1] == 4);
  assert(std::erase_if(v, odd) == 0);

  std::list<int> l{1, 2, 3};
  assert(std::erase_if(l, odd) == 2 && l.front() == 2);
  std::deque<int> d{1, 2, 3};
  assert(std::erase(d, 2) == 1 && d.back() == 3);
  std::unordered_set<int> u{1, 2};
  assert(std::erase_if(u, odd) == 1 && u.count(2) == 1);
  std::string s = "abca";
  assert(std::erase(s, 'a') == 2 && s == "bc");
}
