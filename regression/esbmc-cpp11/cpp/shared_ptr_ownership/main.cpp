#include <cassert>
#include <memory>

int destroyed = 0, deleted = 0;

struct base
{
};

struct derived : base
{
  ~derived()
  {
    ++destroyed;
  }
};

struct pair
{
  int first, second;
};

int main()
{
  {
    std::shared_ptr<base> p(new derived);
  }
  assert(destroyed == 1);

  {
    std::shared_ptr<int> p(new int(3), [](int *q) {
      ++deleted;
      delete q;
    });
    std::shared_ptr<int> q = p;
    p.reset();
    assert(deleted == 0 && *q == 3);
  }
  assert(deleted == 1);

  std::shared_ptr<pair> whole = std::make_shared<pair>();
  whole->second = 4;
  std::shared_ptr<int> part(whole, &whole->second);
  whole.reset();
  assert(*part == 4 && part.use_count() == 1);

  std::shared_ptr<int[]> array(new int[2]);
  array[1] = 5;
  assert(array[1] == 5);
}
