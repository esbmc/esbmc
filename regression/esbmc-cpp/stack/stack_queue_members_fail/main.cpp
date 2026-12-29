#include <cassert>
#include <stack>

int main()
{
  std::stack<int> s, t;
  s.emplace(1);
  t.emplace(2);
  assert(s == t);
}
