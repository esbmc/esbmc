// A polymorphic virtual base keeps every base's members in the derived class,
// so access from a nested class must not go through a base subobject.
#include <cassert>

struct Shared
{
  int shared = 4;
  virtual ~Shared()
  {
  }
};

struct Plain
{
  int plain = 3;
};

struct Outer : virtual Shared, Plain
{
  struct Inner
  {
    Outer *owner;
    int read_shared()
    {
      return owner->shared;
    }
    int read_plain()
    {
      return owner->plain;
    }
  };

  Inner inner{this};
  int own = 5;
};

int main()
{
  Outer o;
  assert(o.inner.read_shared() == 4);
  assert(o.inner.read_plain() == 3);
}
