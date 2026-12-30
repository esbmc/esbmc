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
  Lock a, b, c;
  assert(std::try_lock(a, b, c) == -1 && a.held && b.held && c.held);
  a.unlock();
  b.unlock();
  c.fails = true;
  assert(std::try_lock(a, b, c) == 2 && !a.held && !b.held);

  bool caught = false;
  c.throws = true;
  try
  {
    std::try_lock(a, b, c);
  }
  catch (int)
  {
    caught = true;
  }
  assert(caught && !a.held && !b.held);

  caught = false;
  try
  {
    std::lock(a, c);
  }
  catch (int)
  {
    caught = true;
  }
  assert(caught && !a.held);
}
