#include <cassert>
#include <mutex>

int main()
{
  std::mutex a, b, c;
  assert(std::try_lock(a, b, c) == -1);
  assert(!a.try_lock());
  a.unlock();

  // b is taken, so a is released again.
  assert(std::try_lock(a, b, c) == 1);
  assert(a.try_lock());
  a.unlock();
  b.unlock();
  c.unlock();
  std::lock(a, b, c);
  assert(!a.try_lock() && !b.try_lock() && !c.try_lock());
  a.unlock();
  b.unlock();
  c.unlock();
}
