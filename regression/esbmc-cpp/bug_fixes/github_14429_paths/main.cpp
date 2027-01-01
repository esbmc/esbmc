// Inherited access from a nested class through a second base, two levels of
// bases, a virtual base, an inherited method and a reference.
#include <cassert>

struct Root
{
  int root = 1;
};

struct First : Root
{
  int first = 2;
};

struct Second
{
  int second = 3;
  int get()
  {
    return second;
  }
};

struct Shared
{
  int shared = 4;
};

struct Outer : First, Second
{
  struct Inner
  {
    Outer *owner;
    int read_root()
    {
      return owner->root;
    }
    int read_second()
    {
      return owner->second;
    }
    int call_second()
    {
      return owner->get();
    }
    Second *upcast()
    {
      return owner;
    }
    int read_reference(Outer &o)
    {
      return o.second;
    }
    void write(int v)
    {
      owner->second = v;
    }
  };

  Inner inner{this};
  int own = 5;
};

struct VOuter : virtual Shared
{
  struct Inner
  {
    VOuter *owner;
    int read()
    {
      return owner->shared;
    }
  };

  Inner inner{this};
  int own = 6;
};

struct VDerived : VOuter
{
  int other = 7;
};

int main()
{
  Outer o;
  assert(o.inner.read_root() == 1);
  assert(o.inner.read_second() == 3);
  assert(o.inner.call_second() == 3);
  assert(o.inner.upcast()->second == 3);
  assert(o.inner.read_reference(o) == 3);
  o.inner.write(8);
  assert(o.second == 8 && o.first == 2 && o.own == 5);

  VDerived v;
  assert(v.inner.read() == 4);
}
