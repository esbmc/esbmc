// #13438: typeid of a symbolic object builds a type_info whose __impl field
// has its own pointer type, so Z3 accepts it.
#include <cassert>
#include <typeinfo>
struct A
{
  virtual ~A()
  {
  }
};
struct B : A
{
};
struct C : A
{
};
bool nondet_bool();
int main()
{
  bool c = nondet_bool();
  A *s = c ? (A *)new C() : (A *)new B();
  assert(typeid(*s) == typeid(B));
  delete s;
}
