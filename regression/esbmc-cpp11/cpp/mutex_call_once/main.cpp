#include <cassert>
#include <mutex>

int main()
{
  std::once_flag flag;
  bool caught = false;
  int n = 0;
  try
  {
    std::call_once(flag, [] { throw 1; });
  }
  catch (int)
  {
    caught = true;
  }
  assert(caught);

  std::call_once(flag, [&n](int k) { n += k; }, 4);
  std::call_once(flag, [&n](int k) { n += k; }, 4);
  assert(n == 4);
}
