#include <cassert>
#include <memory>

int deleted = 0;

int main()
{
  {
    std::shared_ptr<int> p(new int(3), [](int *q) {
      ++deleted;
      delete q;
    });
  }
  assert(deleted == 0);
}
