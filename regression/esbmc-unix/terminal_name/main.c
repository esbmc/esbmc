#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <string.h>
#include <unistd.h>

int main()
{
  char name[8];
  int error = ttyname_r(0, name, sizeof(name));
  assert(error >= 0);
  if (!error)
    assert(strlen(name) < sizeof(name));
  if (!getlogin_r(name, sizeof(name)))
    assert(strlen(name) < sizeof(name));
  size_t size = confstr(_CS_PATH, name, sizeof(name));
  if (size)
    assert(strlen(name) < size && strlen(name) < sizeof(name));
}
