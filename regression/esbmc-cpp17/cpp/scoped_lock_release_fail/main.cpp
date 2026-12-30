#include <cassert>
#include <mutex>

struct Lock
{
  bool held = false;
  void lock()
  {
    held = true;
  }
  bool try_lock()
  {
    return held = true;
  }
  void unlock()
  {
    assert(held);
    held = false;
  }
};

int main()
{
  Lock a, b, c, d, e;
  std::scoped_lock guard(a, b, c, d, e);
  e.unlock();
}
