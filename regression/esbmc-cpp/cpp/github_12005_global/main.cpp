/* #12005: a function with no body leaves unchanged what it cannot name or
 * modify: an object in an unnamed namespace, the object a reference is bound
 * to, and the dynamic type of a global object. */
#include <cassert>
#include <iostream>

void set();

namespace
{
int hidden = 1;
}

struct A
{
  int a;
  virtual int id()
  {
    return 2;
  }
};

struct B : A
{
  int b;
  int id() override
  {
    return 3;
  }
};

A base;
B derived;
int target;
int &ref = target;

int main()
{
  A *p = &base, *q = &derived;
  set();
  assert(hidden == 1);
  assert(&ref == &target);
  assert(p->id() == 2 && q->id() == 3);
  std::cout << hidden;
}
