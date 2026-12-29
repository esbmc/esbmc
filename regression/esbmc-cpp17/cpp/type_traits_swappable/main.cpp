#include <type_traits>
#include <utility>

struct Abstract
{
  virtual void f() = 0;
};

struct Final final
{
};

struct Immovable
{
  Immovable(Immovable &&) = delete;
};

struct Swappable
{
  Swappable(Swappable &&) = delete;
  friend void swap(Swappable &, Swappable &) noexcept
  {
  }
};

struct Call
{
  int operator()(int) const noexcept
  {
    return 1;
  }
  int operator()(char *)
  {
    return 0;
  }
};

static_assert(std::is_swappable_v<int> && std::is_swappable_v<int[3]>);
static_assert(std::is_swappable_v<Swappable>);
static_assert(std::is_nothrow_swappable_v<Swappable>);
static_assert(!std::is_swappable_v<Immovable>);
static_assert(!std::is_swappable_v<Immovable[2]>);

static_assert(std::is_nothrow_invocable_v<Call, int>);
static_assert(!std::is_nothrow_invocable_v<Call, char *>);
static_assert(!std::is_nothrow_invocable_v<Call, Call>);

static_assert(std::is_abstract_v<Abstract> && std::is_final_v<Final>);
static_assert(std::is_empty_v<Final> && std::is_reference_v<int &>);
static_assert(std::extent_v<int[2][3], 1> == 3);
static_assert(std::has_unique_object_representations_v<int>);
static_assert(!std::has_unique_object_representations_v<float>);

int main()
{
}
