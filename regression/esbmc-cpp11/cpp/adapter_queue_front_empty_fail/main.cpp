#include <queue>

int main()
{
  std::queue<int> q;
  q.push(1);
  q.pop();
  int x = q.front();
  (void)x;
  return 0;
}
