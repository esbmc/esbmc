#include <cassert>
#include <mutex>

struct Lock
{
  bool held = false, fails = false, throws = false;
  void lock()
  {
    held = true;
  }
  bool try_lock()
  {
    if (throws)
      throw 1;
    return held = !fails;
  }
  void unlock()
  {
    held = false;
  }
};

int main()
{
  Lock a, b;
  b.throws = true;
  try
  {
    std::try_lock(a, b);
  }
  catch (int)
  {
    assert(a.held);
  }
}
