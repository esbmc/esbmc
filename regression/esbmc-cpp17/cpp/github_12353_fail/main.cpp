// Issue #12353: std::timespec is declared by <ctime> since C++17.
#include <cassert>
#include <ctime>
int main()
{
  std::timespec const t{1, 2};
  assert(t.tv_sec == 1);
  assert(t.tv_nsec == 3);
  return 0;
}
