#include <map>

int nondet_int();

int main()
{
  std::multimap<int, int> m;
  m.insert(std::make_pair(1, 10));
  m.insert(std::make_pair(2, 20));

  // find() returns end() for a missing key, which must not be erased
  m.erase(m.find(nondet_int()));
}
