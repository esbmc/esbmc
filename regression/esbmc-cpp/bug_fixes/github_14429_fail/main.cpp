// Mid::Inner::read is converted while Mid is still incomplete.
#include <cassert>

struct Base
{
  int n = 4;
};

struct Mid : Base
{
  struct Inner
  {
    Mid *owner;
    int read()
    {
      return owner->n;
    }
  };

  Inner inner{this};
};

struct Derived : Mid
{
  int other = 1;
};

int main()
{
  Derived obj;
  assert(obj.inner.read() == 1);
}
