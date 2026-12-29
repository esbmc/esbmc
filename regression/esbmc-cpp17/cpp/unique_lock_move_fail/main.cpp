#include <cassert>
#include <mutex>
#include <utility>

int main()
{
  std::mutex m;
  std::unique_lock<std::mutex> a(m);
  std::unique_lock<std::mutex> b(std::move(a));
  // b owns the mutex now
  assert(a.owns_lock());
}
