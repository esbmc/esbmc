#include <queue>

int main()
{
  std::priority_queue<int> q;
  q.push(1);
  q.pop();
  int x = q.top();
  (void)x;
  return 0;
}
