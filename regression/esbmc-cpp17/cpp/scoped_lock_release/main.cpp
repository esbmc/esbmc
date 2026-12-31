#include <cassert>
#include <mutex>

int next = 0;

template <class T>
struct Lock
{
  int id;
  bool held;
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
    assert(next == id);
    ++next;
    held = false;
  }
};

int main()
{
  Lock<int> a{0, false}, c{2, false}, e{4, false};
  Lock<char> b{1, false}, d{3, false};
  {
    std::scoped_lock none;
    std::scoped_lock guard(a, b, c, d, e);
    assert(a.held && b.held && c.held && d.held && e.held);
    assert(next == 0);
  }
  assert(next == 5);

  next = 0;
  {
    std::scoped_lock guard(a);
  }
  assert(next == 1);

  next = 0;
  a.lock();
  b.lock();
  try
  {
    std::scoped_lock guard(std::adopt_lock, a, b);
    throw 1;
  }
  catch (int)
  {
  }
  assert(next == 2);
  assert(!a.held && !b.held);
}
