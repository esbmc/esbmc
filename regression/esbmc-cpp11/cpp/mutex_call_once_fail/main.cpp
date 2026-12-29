#include <cassert>
#include <mutex>

int main()
{
  std::once_flag flag;
  int n = 0;
  std::call_once(flag, [&n] { n++; });
  std::call_once(flag, [&n] { n++; });
  assert(n == 2);
}
