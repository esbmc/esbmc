#include <cassert>
#include <queue>
#include <stack>

int main()
{
  std::stack<int> s;
  s.push(1);
  s.push(2);
  assert(s.top() == 2);
  s.pop();
  assert(s.top() == 1);

  std::queue<int> q;
  q.push(1);
  q.push(2);
  assert(q.front() == 1 && q.back() == 2);
  q.pop();
  assert(q.front() == 2);

  std::priority_queue<int> p;
  p.push(3);
  p.push(5);
  p.push(1);
  assert(p.top() == 5);
  p.pop();
  assert(p.top() == 3);
  return 0;
}
