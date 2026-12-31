#include <cassert>
#include <queue>
#include <stack>
#include <vector>

int main()
{
  std::stack<int> s;
  s.emplace(1);
  s.push(2);
  std::stack<int> t(s);
  assert(s == t);
  s.pop();
  assert(s != t && s < t);
  std::swap(s, t);
  assert(s.top() == 2 && t.size() == 1);

  std::stack<int, std::vector<int>> v;
  v.emplace(3);
  assert(v.top() == 3);

  std::queue<int> q, r;
  q.emplace(1);
  q.push(2);
  const std::queue<int> &c = q;
  assert(c.front() == 1 && c.back() == 2);
  q.swap(r);
  assert(q.empty() && r.size() == 2 && q != r);
}
