#include <cassert>
struct Part
{
  void *link;
  unsigned char data[8];
};
struct Object
{
  Part a, b;
};
int main(int argc, char **)
{
  Object obj{};
  void **slot = argc > 1 ? &obj.a.link : &obj.b.link;
  void *value = &obj.a;
  *slot = value;
  assert(obj.b.link == value);
}
