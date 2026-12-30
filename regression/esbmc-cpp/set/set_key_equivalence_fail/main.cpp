#include <cassert>
#include <set>

struct by_last_digit
{
  bool operator()(int a, int b) const
  {
    return a % 10 < b % 10;
  }
};

int main()
{
  std::set<int, by_last_digit> s;
  s.insert(1);
  s.insert(11);
  assert(s.size() == 2);
}
