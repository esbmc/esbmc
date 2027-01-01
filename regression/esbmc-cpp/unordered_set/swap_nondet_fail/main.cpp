#include <cassert>
#include <unordered_set>

int nondet_int();

int main()
{
  std::unordered_set<int> c, d;
  c.insert(1);
  d.insert(2);
  auto it = c.begin();
  if (nondet_int())
    c.swap(d);
  c.erase(it); // it may point into d
}
