#include <cassert>
#include <memory>

std::auto_ptr<int> make(int value)
{
  return std::auto_ptr<int>(new int(value));
}

int main()
{
  std::auto_ptr<int> p = make(3);
  std::auto_ptr<int> q(p);
  assert(p.get() == 0 && *q == 3);

  p = q;
  p.reset(new int(4));
  int *raw = p.release();
  assert(*raw == 4);
  delete raw;
}
