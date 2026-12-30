#include <cassert>
#include <set>

struct item
{
  int key, value;
};

struct by_key
{
  bool operator()(const item &a, const item &b) const
  {
    return a.key < b.key;
  }
};

struct by_last_digit
{
  bool operator()(int a, int b) const
  {
    return a % 10 < b % 10;
  }
};

int main()
{
  item one = {1, 1}, other = {1, 2};
  std::set<item, by_key> s;
  assert(s.insert(one).second && !s.insert(other).second);
  assert(s.count(other) == 1 && s.find(other)->value == 1);

  std::multiset<int, by_last_digit> m;
  m.insert(1);
  m.insert(11);
  assert(m.count(21) == 2 && m.erase(31) == 2 && m.empty());

  int a[2] = {5, 15};
  std::set<int, by_last_digit> digits(a, a + 2);
  assert(digits.size() == 1 && digits.count(25) == 1);
}
