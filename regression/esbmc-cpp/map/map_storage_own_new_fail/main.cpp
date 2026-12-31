// A map takes and returns its storage through the program's own operators.
#include <cassert>
#include <cstddef>
#include <map>

alignas(16) unsigned char pool[1024];
int live = 0;

void *operator new(std::size_t n)
{
  assert(n <= sizeof(pool) && live == 0);
  ++live;
  return pool;
}

void operator delete(void *p) noexcept
{
  assert(p == pool);
  --live;
}

int main()
{
  {
    std::map<int, int> m;
    m[1] = 5;
    assert(m[1] == 5);
    assert(live == 1);
  }
  assert(live != 0);
  return 0;
}
