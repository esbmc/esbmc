// Plan WI-4: the member types of std::unique_ptr ([unique.ptr.single.general]).
#include <cassert>
#include <memory>
#include <type_traits>

struct handle
{
  int id;
  handle(std::nullptr_t = nullptr) : id(0)
  {
  }
  explicit handle(int i) : id(i)
  {
  }
  explicit operator bool() const
  {
    return id != 0;
  }
  bool operator==(handle other) const
  {
    return id == other.id;
  }
  bool operator!=(handle other) const
  {
    return id != other.id;
  }
};

int closed = 0;

struct closer
{
  using pointer = handle;
  void operator()(handle h) const
  {
    closed = h.id;
  }
};

struct plain
{
  void operator()(int *p) const
  {
    delete p;
  }
};

template <class A, class B>
constexpr bool same = std::is_same<A, B>::value;

using owner = std::unique_ptr<int>;
static_assert(same<owner::element_type, int>, "");
static_assert(same<owner::pointer, int *>, "");
static_assert(same<owner::deleter_type, std::default_delete<int>>, "");

using array = std::unique_ptr<int[]>;
static_assert(same<array::element_type, int>, "");
static_assert(same<array::pointer, int *>, "");
static_assert(same<array::deleter_type, std::default_delete<int[]>>, "");

static_assert(same<std::unique_ptr<int, plain>::pointer, int *>, "");
static_assert(same<std::unique_ptr<int, const plain &>::pointer, int *>, "");
static_assert(same<std::unique_ptr<int, closer>::pointer, handle>, "");
static_assert(same<std::unique_ptr<int[], closer>::pointer, handle>, "");

int main()
{
  owner p;
  p = std::make_unique<decltype(p)::element_type>(7);
  owner::pointer raw = p.get();
  assert(*raw == 7);

  {
    std::unique_ptr<int, closer> h(handle(3));
    assert(h && h.get().id == 3);
    h.reset(handle(4));
    assert(closed == 3);
  }
  assert(closed == 4);
  return 0;
}
