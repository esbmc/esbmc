#include <cassert>
#include <unordered_set>

int nondet_int();

int main()
{
  std::unordered_set<int> c, d;
  c.insert(1);
  d.insert(2);
  auto it = c.begin();
  auto other = d.begin();
  if (nondet_int())
    c.swap(d);
  if (nondet_int())
    c.swap(d);
  assert(*it == 1 && *other == 2);
  c.erase(c.begin() == it ? it : other);
  assert(c.empty() && d.size() == 1);
}
