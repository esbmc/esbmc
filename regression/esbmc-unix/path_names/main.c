#include <assert.h>
#include <libgen.h>
#include <string.h>

static void check(const char *path, const char *directory, const char *name)
{
  char copy[12];
  strcpy(copy, path);
  assert(strcmp(dirname(copy), directory) == 0);
  strcpy(copy, path);
  assert(strcmp(basename(copy), name) == 0);
}

int main()
{
  check("/usr/lib", "/usr", "lib");
  check("/usr//", "/", "usr");
  check("a//b/", "a", "b");
  check("usr", ".", "usr");
  check("//", "/", "/");
  check("", ".", ".");
  assert(strcmp(basename(0), ".") == 0);
}
