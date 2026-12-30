#include <cassert>
#include <mutex>

struct Lock
{
  bool held = false, throws = false;
  void lock()
  {
    try_lock();
  }
  bool try_lock()
  {
    if (throws)
      throw 1;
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
  Lock a, b, c;
  a.throws = true;
  bool caught = false;
  try
  {
    std::scoped_lock guard(a, b, c);
  }
  catch (int)
  {
    caught = true;
  }
  assert(!caught);
}
