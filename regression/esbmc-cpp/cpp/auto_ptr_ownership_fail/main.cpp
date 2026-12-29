#include <cassert>
#include <memory>

int main()
{
  std::auto_ptr<int> p(new int(3));
  std::auto_ptr<int> q = p;
  assert(*p == 3);
}
