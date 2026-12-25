#include <assert.h>
#include <errno.h>
#include <inttypes.h>

int main(void)
{
  char *end;

  assert(strtoumax("12", &end, 10) == 12);
  assert(*end == 0);
  assert(strtoumax("0x1fz", &end, 0) == 31);
  assert(*end == 'z');
  assert(strtoumax("-1", &end, 10) == UINTMAX_MAX);

  assert(strtoimax("-12a", &end, 10) == -12);
  assert(*end == 'a');
  assert(strtoimax("-8000000000000000", &end, 16) == INTMAX_MIN);

  errno = 0;
  assert(strtoimax("8000000000000000", &end, 16) == INTMAX_MAX);
  assert(errno == ERANGE);
  return 0;
}
