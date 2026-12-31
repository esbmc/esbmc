#include <util/irep/location.h>

std::string locationt::as_string() const
{
  std::string dest;

  const irep_idt &file = get_file();
  const irep_idt &line = get_line();
  const irep_idt &column = get_column();
  const irep_idt &function = get_function();

  if (!file.empty())
  {
    if (!dest.empty())
      dest += ' ';
    dest += "file " + id2string(file);
  }
  if (!line.empty())
  {
    if (!dest.empty())
      dest += ' ';
    dest += "line " + id2string(line);
  }
  if (!column.empty())
  {
    if (!dest.empty())
      dest += ' ';
    dest += "column " + id2string(column);
  }
  if (!function.empty())
  {
    if (!dest.empty())
      dest += ' ';
    dest += "function " + id2string(function);
  }

  return dest;
}

std::ostream &operator<<(std::ostream &out, const locationt &location)
{
  if (location.is_nil())
    return out;

  out << location.as_string();

  return out;
}
