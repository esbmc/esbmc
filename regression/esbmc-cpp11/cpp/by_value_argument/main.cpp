#include <cassert>

int alive = 0;

struct Owner
{
  int *p;

  explicit Owner(int v) : p(new int(v))
  {
    ++alive;
  }
  Owner(Owner &&other) : p(other.p)
  {
    other.p = nullptr;
    ++alive;
  }
  ~Owner()
  {
    delete p;
    --alive;
  }
};

struct Holder
{
  Owner owner;
  explicit Holder(Owner o) : owner(static_cast<Owner &&>(o))
  {
  }
};

int take(Owner o)
{
  Owner mine(static_cast<Owner &&>(o));
  if (*mine.p == 0)
    throw 1;
  return *mine.p;
}

int unnamed(Owner)
{
  return 1;
}

struct Base
{
  virtual int get(Owner o)
  {
    return 0;
  }
};

struct Derived : Base
{
  int get(Owner o) override
  {
    return take(static_cast<Owner &&>(o));
  }
};

int main()
{
  {
    Holder h(Owner(3));
    assert(*h.owner.p == 3 && alive == 1);
  }
  assert(take(Owner(4)) == 4);

  int (*f)(Owner) = take;
  assert(f(Owner(5)) == 5 && unnamed(Owner(6)) == 1);

  Derived d;
  Base &b = d;
  assert(b.get(Owner(7)) == 7);

  bool caught = false;
  try
  {
    take(Owner(0));
  }
  catch (int)
  {
    caught = true;
  }
  assert(caught && alive == 0);
}
