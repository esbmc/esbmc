#include <cassert>
#include <string>
#include <system_error>

enum class Status
{
  ok = 0,
  bad = 1
};

namespace std
{
template <>
struct is_error_code_enum<Status> : true_type
{
};
} // namespace std

struct Category : std::error_category
{
  const char *name() const noexcept override
  {
    return "status";
  }
  std::string message(int v) const override
  {
    return v == 1 ? "bad" : "ok";
  }
};

const Category category;

std::error_code make_error_code(Status s)
{
  return std::error_code((int)s, category);
}

std::error_code run(bool fail)
{
  if (fail)
    return Status::bad;
  return Status::ok;
}

int main()
{
  std::error_code e = run(true);
  assert(e && e == Status::bad && e.message() == "bad");
  assert(!run(false));

  std::error_code f(2, std::generic_category());
  assert(f == std::errc::no_such_file_or_directory);
  assert(f != std::errc::permission_denied);
  assert(e != std::errc::operation_not_permitted);
}
